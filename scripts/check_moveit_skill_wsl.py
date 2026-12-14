"""Exercise the public ROS action cancellation contract on the actual simulator."""
from pathlib import Path
import json
import os
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from t701_interfaces.action import DualPickPlace


def wait(node, future, timeout=180):
    rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
    if not future.done():
        raise TimeoutError('Action check timed out')
    return future.result()


def main():
    root = Path(os.environ['T701_PROJECT_ROOT'])
    rclpy.init()
    node = Node('t701_skill_cancel_check')
    action = ActionClient(node, DualPickPlace, '/t701/dual_pick_place')
    assert action.wait_for_server(timeout_sec=10)
    feedback = []
    goal = DualPickPlace.Goal(seed=20261208, output_directory='outputs/moveit-skill-cancel-check', planner_pipeline='ompl')
    handle = wait(node, action.send_goal_async(goal, feedback_callback=lambda m: feedback.append(m.feedback.phase)))
    assert handle.accepted
    canceled = wait(node, handle.cancel_goal_async())
    assert canceled.goals_canceling
    result = wait(node, handle.get_result_async())
    assert result.status == 5 and not result.result.success
    report = json.loads(result.result.report_json)
    assert 'canceled' in report.get('error', '').lower(), report
    validation = {'status': 'passed', 'action_status': result.status, 'success': result.result.success,
                  'error': report['error'], 'feedback': feedback, 'home_requested': False}
    (root / 'outputs/moveit-service/cancel-validation.json').write_text(json.dumps(validation, indent=2))
    print(json.dumps(validation), flush=True)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
