// moss-live — full-duplex MOSS-Live 1.1 voice control in the composer actions row.
// Uncompiled ESM, one self-contained file: the loader resolves only @hermes/plugin-sdk
// and react*, and JSX is unavailable in this format, so every element goes through
// createElement. The MOSS key never reaches this window — the backend relay owns it.
//
// Wire (matches moss_live/relay.py):
//   -> audio(base64 16k s16le) | chunk_done | playback_done | playback_stopped | close
//   <- ready | state | audio(base64 48k s16le) | audio_done | clear_playback |
//      in_text | out_text | delegation | usage | error
import { icons, resolveSiblingWsUrl, useValue } from '@hermes/plugin-sdk'
import { createElement as h, useEffect, useRef, useState } from 'react'

const PLUGIN_ID = 'moss-live'
const RELAY_PATH = '/api/plugins/moss-live/relay'
const SEND_RATE = 16000
const SEND_CHUNK = 320            // 20 ms @ 16 kHz mono s16le
const PLAY_RATE = 48000

const WORKLET_SOURCE = `
class Capture16k extends AudioWorkletProcessor {
  constructor () {
    super()
    this.queue = new Float32Array(${SEND_CHUNK * 4})
    this.length = 0
    this.carry = 0
  }
  push (frame) {
    if (this.length + frame.length > this.queue.length) {
      const grown = new Float32Array((this.length + frame.length) * 2)
      grown.set(this.queue.subarray(0, this.length))
      this.queue = grown
    }
    this.queue.set(frame, this.length)
    this.length += frame.length
  }
  drain () {
    const step = sampleRate / ${SEND_RATE}
    const out = new Int16Array(Math.max(0, Math.floor(this.length / step)))
    for (let i = 0; i < out.length; i++) {
      const at = i * step + this.carry
      const low = Math.floor(at)
      const high = Math.min(low + 1, this.length - 1)
      const value = this.queue[low] * (1 - (at - low)) + this.queue[high] * (at - low)
      out[i] = Math.max(-1, Math.min(1, value)) * 32767
    }
    this.carry = (this.length / step) % 1
    const used = Math.floor(out.length * step)
    this.queue.copyWithin(0, used)
    this.length -= used
    return out
  }
  process (inputs) {
    const channel = inputs[0] && inputs[0][0]
    if (channel && channel.length) {
      this.push(Float32Array.prototype.slice.call(channel))
      if (this.length >= Math.ceil(${SEND_CHUNK} * (sampleRate / ${SEND_RATE}))) {
        const pcm = this.drain()
        if (pcm.length) this.port.postMessage({ pcm }, [pcm.buffer])
      }
    }
    return true
  }
}
registerProcessor('moss-pcm-out', Capture16k)
`

function toBase64 (pcm) {
  const bytes = new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength)
  let binary = ''
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000))
  }
  return btoa(binary)
}

function fromBase64 (text) {
  const binary = atob(text || '')
  const bytes = new Uint8Array(binary.length)
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i)
  return bytes
}

/** One mic stream -> 16 kHz mono s16le chunks (20 ms). */
async function startCapture (onChunk) {
  const stream = await navigator.mediaDevices.getUserMedia({
    // Same defaults hermes-gemini-live ships: echo cancellation is what stops the model
    // hearing its own speaker output; AGC + noise suppression stay at Chrome's defaults.
    audio: { autoGainControl: true, echoCancellation: true, noiseSuppression: true }
  })
  const context = new AudioContext()
  await context.resume()
  const source = context.createMediaStreamSource(stream)
  const sink = context.createGain()
  sink.gain.value = 0
  source.connect(sink)
  sink.connect(context.destination)
  const stop = () => {
    stream.getTracks().forEach((track) => track.stop())
    void context.close().catch(() => {})
  }
  try {
    const url = URL.createObjectURL(new Blob([WORKLET_SOURCE], { type: 'text/javascript' }))
    await context.audioWorklet.addModule(url)
    URL.revokeObjectURL(url)
    const node = new AudioWorkletNode(context, 'moss-pcm-out')
    node.port.onmessage = (event) => onChunk(event.data.pcm)
    source.connect(node)
    return stop
  } catch {
    const node = context.createScriptProcessor(2048, 1, 1)
    let carry = 0
    node.onaudioprocess = (event) => {
      const input = event.inputBuffer.getChannelData(0)
      const step = context.sampleRate / SEND_RATE
      const count = Math.floor(input.length / step)
      if (!count) return
      const pcm = new Int16Array(count)
      for (let i = 0; i < count; i++) {
        const at = i * step + carry
        pcm[i] = Math.max(-1, Math.min(1, input[Math.min(Math.floor(at), input.length - 1)])) * 32767
      }
      carry = (input.length / step) % 1
      onChunk(pcm)
    }
    source.connect(node)
    node.connect(sink)
    return stop
  }
}

/**
 * Playback of 48 kHz mono s16le speech. Every chunk reports when it REALLY finished,
 * so the backend can forward playback.chunk.completed at roughly real-time pace
 * (Verified: without those acks MOSS sends response.interrupted/playback_timeout).
 */
function createPlayer (onChunkPlayed) {
  const context = new AudioContext()
  const gain = context.createGain()
  gain.connect(context.destination)
  let next = 0
  const live = new Set()
  return {
    play (bytes, meta) {
      const samples = new Int16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength >> 1)
      if (!samples.length) { onChunkPlayed(meta); return }
      const buffer = context.createBuffer(1, samples.length, PLAY_RATE)
      const channel = buffer.getChannelData(0)
      for (let i = 0; i < samples.length; i++) channel[i] = samples[i] / 32767
      const node = context.createBufferSource()
      node.buffer = buffer
      node.connect(gain)
      next = Math.max(next, context.currentTime)
      node.start(next)
      next += buffer.duration
      live.add(node)
      node.onended = () => { live.delete(node); if (!node.__suppress) onChunkPlayed(meta) }
    },
    flush () {
      // Suppress the onended acks of chunks that were cut off mid-play: only a chunk
      // that really finished playing may be acknowledged (official PlaybackLedger).
      live.forEach((node) => { node.__suppress = true; try { node.stop() } catch { /* already done */ } })
      live.clear()
      next = 0
    },
    close () { this.flush(); void context.close().catch(() => {}) }
  }
}

// The call lives at module scope: a composer.actions row is re-rendered by the app,
// and re-rendering must never tear down a live socket.
const call = {
  state: 'idle', detail: '', socket: null, player: null, stopCapture: null,
  inText: '', outText: '', delegations: 0, usage: null, model: '', scopes: new Map(),
  halfDuplex: false, lastAudioAt: 0, hangingUp: false
}
const listeners = new Set()
function publish () { listeners.forEach((fn) => fn({ ...call })) }
function setState (state, detail) { call.state = state; if (detail !== undefined) call.detail = detail || ''; publish() }
function send (frame) {
  const ws = call.socket
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(frame))
}
function message (error) { return (error && (error.message || String(error))) || 'unknown error' }

/** Verified: ctx.socket cannot carry this (receive-only); mint a one-use native grant. */
async function resolveRelayUrl () {
  const mint = window.hermesDesktop?.getPluginWsUrl
  if (typeof mint === 'function') {
    try {
      const url = await Promise.race([
        // main's pluginWsPath() prefixes `/api/plugins/<pluginId>` itself — the path here
        // must be the namespace-relative route (`/relay`), exactly like gemini-live.
        mint({ path: '/relay', pluginId: PLUGIN_ID }),
        new Promise((_, reject) => window.setTimeout(
          () => reject(new Error('Timed out minting the relay WebSocket URL')), 15000))
      ])
      if (typeof url === 'string' && url) return url
    } catch { /* no bridge / wedged mint -> token-mode sibling resolver */ }
  }
  return resolveSiblingWsUrl({}, RELAY_PATH)
}

// Playback ledger — the official MOSS demo's PlaybackLedger, same semantics:
// a chunk is acknowledged only after it actually finished playing, and a reply is
// "drained" (playback.completed) only once its audio_done arrived AND every chunk
// it announced has been played. Never on a timer, never mid-queue.
function scopeOf (runId, turnId) {
  let s = call.scopes.get(runId)
  if (!s) { s = { outstanding: 0, turnId: '', finished: false, drained: false }; call.scopes.set(runId, s) }
  if (turnId) s.turnId = turnId
  return s
}
function maybeDrain (runId) {
  const s = call.scopes.get(runId)
  if (s && s.finished && s.outstanding <= 0 && !s.drained) {
    s.drained = true
    send({ type: 'playback_done', run_id: runId, turn_id: s.turnId })
  }
}
function onChunkPlayed (meta) {
  if (!meta) return
  send({ type: 'chunk_done', chunk_id: meta.chunk_id, run_id: meta.run_id, turn_id: meta.turn_id })
  if (meta.run_id) {
    const s = call.scopes.get(meta.run_id)
    if (s) { s.outstanding = Math.max(0, s.outstanding - 1); maybeDrain(meta.run_id) }
  }
}

function receive (event) {
  let frame
  try { frame = JSON.parse(event.data) } catch { return }
  switch (frame.type) {
    case 'ready':
      call.model = frame.model || ''
      call.halfDuplex = !!frame.half_duplex
      setState('listening', '')
      break
    case 'state':
      setState(frame.state, call.detail)
      break
    case 'audio':
      call.lastAudioAt = Date.now()
      if (call.player) {
        if (frame.run_id) scopeOf(frame.run_id, frame.turn_id).outstanding += 1
        call.player.play(fromBase64(frame.data), {
          chunk_id: frame.chunk_id, run_id: frame.run_id, turn_id: frame.turn_id
        })
      }
      break
    case 'audio_done':
      if (frame.run_id) {
        scopeOf(frame.run_id, frame.turn_id).finished = true
        maybeDrain(frame.run_id)
      }
      break
    case 'clear_playback':
      // Verified interrupt: stop playing immediately, report playback.stopped, keep mic up.
      if (call.player) call.player.flush()
      call.scopes = new Map()
      send({ type: 'playback_stopped' })
      setState('listening', '')
      break
    case 'in_text':
      call.inText = frame.text || ''; publish(); break
    case 'out_text':
      call.outText = frame.text || ''; publish(); break
    case 'delegation':
      call.delegations = frame.count || 0
      publish()
      break
    case 'usage':
      call.usage = frame.usage || null; publish(); break
    case 'error':
      call.detail = frame.detail || 'the MOSS Live call failed'
      publish()
      break
    default: break  // closed vocabulary: new server fields must not become message types
  }
}

function tearDown (detail) {
  call.hangingUp = false
  const ws = call.socket
  call.socket = null
  if (ws) { try { ws.close() } catch { /* already closed */ } }
  if (call.stopCapture) { try { call.stopCapture() } catch { /* best effort */ } }
  call.stopCapture = null
  if (call.player) call.player.close()
  call.player = null
  call.delegations = 0
  setState('idle', detail)
}

async function start () {
  if (call.state !== 'idle') return
  setState('connecting', '')
  call.inText = ''; call.outText = ''; call.usage = null; call.delegations = 0
  call.scopes = new Map()
  call.player = createPlayer(onChunkPlayed)
  let url
  try { url = await resolveRelayUrl() } catch (error) { tearDown(message(error)); return }
  const ws = new WebSocket(url)
  call.socket = ws
  ws.onopen = async () => {
    setState('listening', '')
    try {
      call.stopCapture = await startCapture((pcm) => {
        // half-duplex fallback (same as hermes-gemini-live): when the speaker beats the
        // echo canceller the model hears itself and barges in; mute the uplink while it
        // speaks. Costs talk-over interruption, so it is an opt-in env flag.
        if (call.halfDuplex && Date.now() - call.lastAudioAt < 600) return
        send({ type: 'audio', data: toBase64(pcm) })
      })
    } catch (error) {
      call.detail = 'microphone unavailable: ' + message(error)
      publish()
    }
  }
  ws.onmessage = receive
  ws.onclose = () => {
    if (call.socket !== ws) return
    tearDown(call.hangingUp ? '' : (call.detail || 'the voice call dropped'))
  }
  ws.onerror = () => { call.detail = 'the relay socket failed'; publish() }
}

function stop () {
  if (call.state === 'idle' || call.hangingUp) return
  call.hangingUp = true
  send({ type: 'close' })   // backend -> session.close -> session.closed(usage)
  // Stay on the socket briefly so the usage receipt (session.closed) still arrives;
  // the relay closes it right after. A missing receipt must not wedge the button.
  window.setTimeout(() => { if (call.hangingUp) tearDown('') }, 4000)
}

// UI copy: follow the host language, English fallback (catalog review: no Chinese-only controls).
const uiText = (() => {
  const zh = /^zh/i.test((typeof navigator !== 'undefined' && (navigator.language || '')) || '')
  return {
    connecting: zh ? '连接中' : 'Connecting',
    listening: zh ? '聆听中' : 'Listening',
    thinking: zh ? '思考中' : 'Thinking',
    speaking: zh ? '说话中' : 'Speaking',
    working: zh ? 'Hermes 工作中' : 'Hermes working',
    workingN: (n) => zh ? `Hermes 工作中 (${n})` : `Hermes working (${n})`,
    title: zh ? 'MOSS Live 1.1 实时语音' : 'MOSS Live 1.1 realtime voice',
    ariaLive: zh ? '挂断 MOSS Live' : 'End MOSS Live call',
    ariaIdle: zh ? '开始 MOSS Live 语音' : 'Start MOSS Live call',
    usage: (s) => zh ? `通话结束 · 音频 ${s}s` : `Call ended · audio ${s}s`
  }
})()

const STATE_LABEL = {
  idle: 'MOSS Live', connecting: uiText.connecting, listening: uiText.listening,
  thinking: uiText.thinking, speaking: uiText.speaking, working: uiText.working
}

function TalkControl () {
  const [, force] = useState(0)
  useEffect(() => {
    const fn = () => force((n) => n + 1)
    listeners.add(fn)
    return () => listeners.delete(fn)
  }, [])
  const live = call.state !== 'idle'
  const label = call.delegations > 0
    ? uiText.workingN(call.delegations)
    : (STATE_LABEL[call.state] || call.state)
  return h('div', { style: { display: 'flex', alignItems: 'center', gap: 8 } },
    h('button', {
      type: 'button',
      title: uiText.title,
      'aria-label': live ? uiText.ariaLive : uiText.ariaIdle,
      onClick: live ? stop : start,
      style: {
        display: 'inline-flex', alignItems: 'center', gap: 6,
        padding: '4px 10px', borderRadius: 999, cursor: 'pointer',
        border: '1px solid var(--border)', background: live ? 'var(--accent)' : 'transparent',
        color: live ? 'var(--card)' : 'var(--foreground)', fontSize: 12
      }
    },
      h('span', { 'aria-hidden': true }, live ? '■' : '●'),
      h('span', null, label)),
    (call.inText || call.outText || call.usage || call.detail)
      ? h('div', { style: { fontSize: 11, color: 'var(--muted-foreground)', maxWidth: 320,
          overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' } },
          call.detail ? call.detail
            : call.usage
              ? uiText.usage(Math.round((call.usage.audio_duration_ms || 0) / 1000))
              : (call.outText || call.inText))
      : null)
}

export default {
  id: PLUGIN_ID,
  name: 'MOSS Live',
  defaultEnabled: true,
  register (ctx) {
    ctx.register({
      id: 'talk',
      area: 'composer.actions',
      order: 40,
      render: () => h(TalkControl, {})
    })
  }
}
