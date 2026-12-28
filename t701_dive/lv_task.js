// Use the same control socket and generation as the LV station.
export function submitPickPlace(socket, state) {
  if (!state || !Number.isInteger(state.generation)) throw Error('Missing station generation')
  socket.send(JSON.stringify({op: 'pick_place', generation: state.generation}))
}
export function mountTask(getSocket, getState) {
  const button = document.createElement('button')
  const progress = document.createElement('strong')
  button.disabled = true
  button.textContent = '雙臂取放'
  button.onclick = () => { button.disabled = true; submitPickPlace(getSocket(), getState()) }
  document.querySelector('.actions').prepend(progress, button)
  return (state, connected) => {
    const job = state?.job
    button.disabled = !connected || !job || ['QUEUED','RUNNING','CANCELLING'].includes(job.status)
    const stage = job?.progress?.stage || job?.stage || ''
    progress.textContent = connected ? [job?.status, stage].filter(Boolean).join(' · ') : '離線'
    progress.title = job?.error || job?.missing?.join(', ') || job?.id || ''
  }
}
