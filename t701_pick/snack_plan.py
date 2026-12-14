"""Measured, object-relative grasp paths sent through native cuMotion."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from t701_pick.dual_plan import Segment, SIDES, state_of


def select_grasp(candidates, world_object, *, arm=None, initial_q=None, object_size=(.09,.0374,.032),placement_validator=None,ik_qp_iterations=200,max_opening=.065,contact_offset_m=.010):
    """Keep GraspGen-X yaw and refine the contact center with FoundationPose."""
    pose = np.asarray(world_object)
    rejected = []
    # Prefer scored, vertical OBB candidates when confidence is comparable.
    utility = np.asarray(candidates['scores']) + .20*np.array([tag == 'obb' for tag in candidates['candidate_source']])
    for index in np.argsort(utility)[::-1]:
        candidate = np.asarray(candidates['world_from_tcp'][index])
        if candidate[2, 0] > -.985:
            rejected.append([int(index), 'approach not near vertical'])
            continue
        required_opening = float(np.abs(pose[:3, :3].T @ candidate[:3, 1]) @ np.asarray(object_size))
        if required_opening > max_opening:
            rejected.append([int(index), 'projected carton width exceeds gripper clearance'])
            continue
        # Symmetric parallel fingers: flip Y/Z to prefer the nearest SDK branch.
        refined = candidate.copy()
        refined[:3, 3] = pose[:3, 3]+[0, 0, contact_offset_m]
        if np.linalg.norm(refined[:3, 3]-candidate[:3, 3]) > .035:
            rejected.append([int(index), 'contact-center correction exceeds 35mm'])
            continue
        if arm is not None:
            viable = False
            seed_strategy = 'current_ready'
            for symmetry in (1, -1):
                proposal = refined.copy()
                proposal[:3, 1:3] *= symmetry
                try:
                    above_q = arm.ik(proposal[:3, 3]+[0, 0, .10], proposal[:3, :3], initial_q,
                                     iterations=1000, qp_iterations=ik_qp_iterations)
                    arm.ik(proposal[:3, 3], proposal[:3, :3], above_q, iterations=1000, qp_iterations=ik_qp_iterations)
                    refined = proposal
                    viable = True
                    break
                except RuntimeError:
                    continue
            if not viable:
                for seed_name, seed in [('joint_midpoint', (arm.lower+arm.upper)/2), ('reference', None)]:
                    for symmetry in (1, -1):
                        proposal = refined.copy()
                        proposal[:3, 1:3] *= symmetry
                        try:
                            # Solve contact first, then withdraw along the same IK branch.
                            contact_q = arm.ik(proposal[:3, 3], proposal[:3, :3], seed,
                                               iterations=600, qp_iterations=0)
                            above_q = arm.ik(proposal[:3, 3]+[0, 0, .10], proposal[:3, :3], contact_q,
                                             iterations=1000, qp_iterations=ik_qp_iterations)
                            refined = proposal
                            seed_strategy = seed_name+'_contact_first'
                            viable = True
                            break
                        except RuntimeError:
                            continue
                    if viable:
                        break
            if not viable:
                rejected.append([int(index), 'Bounded SDK approach/grasp IK rejected both finger symmetries'])
                continue
        metadata = {'candidate_index': int(index), 'confidence': candidates['scores'][index],
                          'source': candidates['candidate_source'][index],
                          'projected_width_m': required_opening,
                          'contact_offset_m':contact_offset_m,
                          'contact_refinement_m': float(np.linalg.norm(refined[:3, 3]-candidate[:3, 3])),
                          'rejected': rejected}
        if arm is not None:
            metadata.update(pregrasp_q=np.asarray(above_q).tolist(), ik_seed_strategy=seed_strategy)
        if placement_validator is not None:
            accepted,detail=placement_validator(refined,metadata)
            if not accepted:
                rejected.append([int(index),'placement constraint rejected: '+str(detail)])
                continue
            metadata['placement_validation']=detail
        return refined, metadata
    raise ValueError('No grasp candidate satisfies T701 tabletop constraints: '+str(rejected))


def build_sort_plan(arms, initial_q, grasp_tcp, object_poses, destinations, planner, table, plates, *, pregrasp_q=None):
    q = {s: initial_q[s].copy() for s in SIDES}
    positions = {s: arms[s].fk(q[s])[:3, 3] for s in SIDES}
    initial_rot = {s: arms[s].fk(q[s])[:3, :3] for s in SIDES}
    gaps = dict.fromkeys(SIDES, .075)
    segments = []
    phases = ('approach', 'descend', 'close', 'lift', 'transfer', 'lower', 'release', 'retreat')
    for phase in phases:
        paths = {}
        for side in SIDES:
            grab = np.asarray(grasp_tcp[side])
            drop = destinations[side] + grab[:3, 3]-object_poses[side][:3, 3]
            target = grab[:3, 3] if phase in ('descend', 'close') else drop
            if phase in ('approach', 'lift'):
                target = grab[:3, 3]+[0, 0, .10]
            elif phase in ('transfer', 'retreat'):
                target = drop+[0, 0, .10]
            path = [q[side].copy()]
            rotations = Slerp([0, 1], Rotation.from_matrix([initial_rot[side], grab[:3, :3]]))
            alphas = [1.] if phase in ('approach', 'transfer', 'retreat') else np.linspace(0, 1, 25)[1:]
            for alpha in alphas:
                rotation = rotations(alpha).as_matrix() if phase == 'approach' else grab[:3, :3]
                try:
                    next_q = (np.asarray(pregrasp_q[side]) if phase == 'approach' and pregrasp_q is not None
                              else arms[side].ik(positions[side]*(1-alpha)+target*alpha, rotation, path[-1]))
                except RuntimeError as error:
                    raise RuntimeError(f'{side} {phase} IK failed at {alpha:.3f}: {error}') from error
                if len(alphas)>1 and np.max(np.abs(next_q-path[-1])) > .15:
                    raise RuntimeError(side+' IK branch jump')
                path.append(next_q)
            paths[side] = np.asarray(path)
        held = phase in ('lift', 'transfer', 'lower', 'release')
        released = phase == 'retreat'
        objects = []
        for side in SIDES:
            pose = object_poses[side]
            objects.append({'name': side+'_snack', 'position': (destinations[side] if released else pose[:3, 3]).tolist(),
                'rotation': pose[:3, :3].tolist(), 'size': [.090, .0374, .032],
                'physical_size': [.090, .0374, .032], 'allow_gripper': side,
                'held_by': side if held else None,
                'tcp_from_object': (np.linalg.inv(grasp_tcp[side]) @ pose).tolist()})
        objects += plates
        planned = planner.plan_paths(phase, paths, gaps, objects)
        end_gaps = dict.fromkeys(SIDES, .0294 if phase in ('close', 'lift', 'transfer', 'lower') else .075)
        duration = 2. if phase not in ('close', 'release') else 1.
        if phase in ('approach', 'transfer', 'retreat'):
            duration = max(duration, max(np.max(np.abs(path[-1]-path[0])) for path in planned.values())/.6)
        segment = Segment(phase, duration, planned, dict(gaps), end_gaps, objects)
        check = arms['right'].request('mesh_collision', states=segment.dense_states(), table=table, objects=objects)
        if not check['safe']:
            raise RuntimeError('Mesh preflight rejected '+phase+': '+str(check))
        segments.append(segment)
        for side in SIDES:
            q[side] = planned[side][-1]
            positions[side] = arms[side].fk(q[side])[:3, 3]
        gaps = end_gaps
    return segments
