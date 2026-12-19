// ClearCall web client: the same call flow as the phone app (app/src/call/useCall.ts),
// so a browser on this computer can call the phone.
/* global io */

const ICE_SERVERS = [{ urls: 'stun:stun.l.google.com:19302' }];
const CAPTURE = { width: 640, height: 480, frameRate: 30 };
const PRESETS = {
  normal: { label: 'Normal', maxBitrate: undefined, scaleResolutionDownBy: 1, maxFramerate: undefined },
  weak: { label: 'Weak network (240p · 150 kbps)', maxBitrate: 150_000, scaleResolutionDownBy: 2, maxFramerate: 15 },
};
const STATUS_TEXT = {
  starting: 'Starting camera…',
  waiting: 'Waiting for the other person to join…',
  connecting: 'Connecting…',
  connected: '',
  reconnecting: 'Connection unstable, reconnecting…',
  'room-full': 'This room already has two people.',
  error: 'Something went wrong.',
};

const $ = id => document.getElementById(id);
const roomInput = $('room');
const joinBtn = $('joinBtn');

let socket = null;
let pc = null;
let localStream = null;
let roomId = null;
let quality = 'normal';
let pendingCandidates = [];
let statsTimer = null;
// Captions (see app/src/captions.ts for the protocol):
//   {type:'want', on} = 'please send me captions'; {type:'text', text, final} = caption text.
let dc = null;
let ccOn = false; // we want to read the other person's words
let captionLines = [];
let captionPartial = '';
let captionStatus = ''; // e.g. the other phone is still downloading its speech model
let recognizer = null; // transcribes OUR mic while the other side asks for captions
let peerWantsCaptions = false;

roomInput.value = new URLSearchParams(location.search).get('room') ?? '';
const validRoom = () => /^[A-Za-z0-9_-]{3,32}$/.test(roomInput.value.trim());
const updateJoin = () => (joinBtn.disabled = !validRoom());
roomInput.addEventListener('input', updateJoin);
roomInput.addEventListener('keydown', e => e.key === 'Enter' && validRoom() && join());
joinBtn.addEventListener('click', join);
updateJoin();

function setStatus(status, message) {
  $('status').textContent = message ?? STATUS_TEXT[status];
  if (status === 'connected') startStats();
  else stopStats();
}

async function join() {
  roomId = roomInput.value.trim();
  $('joinError').textContent = '';
  try {
    localStream = await navigator.mediaDevices.getUserMedia({
      audio: true,
      video: { width: CAPTURE.width, height: CAPTURE.height, frameRate: CAPTURE.frameRate },
    });
  } catch (e) {
    $('joinError').textContent = `Could not open camera/microphone: ${e.message}`;
    return;
  }

  $('join').hidden = true;
  $('call').classList.add('active');
  $('local').srcObject = localStream;
  history.replaceState(null, '', `?room=${encodeURIComponent(roomId)}`);
  setStatus('starting');

  socket = io({ transports: ['websocket'] });
  socket.on('connect', () => socket.emit('join', { roomId }));
  socket.on('joined', ({ peers }) => setStatus(peers === 0 ? 'waiting' : 'connecting'));
  socket.on('peer-joined', startAsCaller);
  socket.on('peer-left', () => {
    closePeer();
    setStatus('waiting');
  });
  socket.on('signal', ({ data }) => handleSignal(data));
  socket.on('room-full', () => setStatus('room-full'));
  socket.on('error-message', ({ message }) => setStatus('error', message));
  socket.on('connect_error', err => setStatus('error', `Can't reach server: ${err.message}`));
}

function send(data) {
  socket?.emit('signal', { roomId, data });
}

function createPeer() {
  closePeer();
  pc = new RTCPeerConnection({ iceServers: ICE_SERVERS });
  localStream.getTracks().forEach(track => pc.addTrack(track, localStream));

  // Captions channel: negotiated with the same id on both sides, no extra signaling.
  dc = pc.createDataChannel('captions', { negotiated: true, id: 0, ordered: true });
  dc.addEventListener('open', () => ccOn && sendCaption({ type: 'want', on: true }));
  dc.addEventListener('message', e => onCaptionMessage(e.data));

  pc.addEventListener('icecandidate', ({ candidate }) => {
    if (!candidate) return;
    send({
      type: 'candidate',
      candidate: { candidate: candidate.candidate, sdpMid: candidate.sdpMid, sdpMLineIndex: candidate.sdpMLineIndex },
    });
  });
  pc.addEventListener('track', ({ streams }) => {
    if (streams[0]) $('remote').srcObject = streams[0];
  });
  const thisPc = pc;
  pc.addEventListener('connectionstatechange', () => {
    if (thisPc !== pc) return;
    if (pc.connectionState === 'connected') {
      setStatus('connected');
      applyQuality();
    } else if (pc.connectionState === 'disconnected') {
      setStatus('reconnecting');
    } else if (pc.connectionState === 'failed') {
      setStatus('error', 'Connection failed. Make sure the phone and this computer are on the same Wi-Fi.');
    }
  });
  return pc;
}

function closePeer() {
  dc = null;
  setPeerWantsCaptions(false);
  pc?.close();
  pc = null;
  pendingCandidates = [];
  $('remote').srcObject = null;
  stopStats();
}

async function flushCandidates() {
  for (const c of pendingCandidates) await pc.addIceCandidate(c);
  pendingCandidates = [];
}

async function startAsCaller() {
  const peer = createPeer();
  setStatus('connecting');
  const offer = await peer.createOffer();
  await peer.setLocalDescription(offer);
  send({ type: 'offer', sdp: offer.sdp });
}

async function handleSignal(data) {
  try {
    if (data.type === 'offer') {
      const peer = createPeer();
      setStatus('connecting');
      await peer.setRemoteDescription({ type: 'offer', sdp: data.sdp });
      await flushCandidates();
      const answer = await peer.createAnswer();
      await peer.setLocalDescription(answer);
      send({ type: 'answer', sdp: answer.sdp });
    } else if (data.type === 'answer') {
      if (!pc) return;
      await pc.setRemoteDescription({ type: 'answer', sdp: data.sdp });
      await flushCandidates();
    } else if (data.type === 'candidate') {
      if (pc?.remoteDescription) await pc.addIceCandidate(data.candidate);
      else pendingCandidates.push(data.candidate);
    }
  } catch (e) {
    console.warn('signal handling failed', e);
  }
}

// Weak-network simulation: cap what we send, exactly like the phone app.
async function applyQuality() {
  if (!pc) return;
  const preset = PRESETS[quality];
  for (const sender of pc.getSenders()) {
    if (sender.track?.kind !== 'video') continue;
    const params = sender.getParameters();
    if (!params.encodings?.length) continue;
    const enc = params.encodings[0];
    if (preset.maxBitrate) enc.maxBitrate = preset.maxBitrate;
    else delete enc.maxBitrate;
    if (preset.maxFramerate) enc.maxFramerate = preset.maxFramerate;
    else delete enc.maxFramerate;
    enc.scaleResolutionDownBy = preset.scaleResolutionDownBy;
    try {
      await sender.setParameters(params);
    } catch (e) {
      console.warn('setParameters failed', e);
    }
  }
}

$('weak').addEventListener('click', () => {
  quality = quality === 'weak' ? 'normal' : 'weak';
  $('weak').classList.toggle('on', quality === 'weak');
  $('weak').textContent = quality === 'weak' ? 'Weak-network mode ON (240p · 150 kbps)' : 'Simulate weak network';
  applyQuality();
});

$('micBtn').addEventListener('click', () => {
  const track = localStream?.getAudioTracks()[0];
  if (!track) return;
  track.enabled = !track.enabled;
  // Muted means muted: no captions either.
  if (track.enabled) startRecognizer();
  else stopRecognizer();
  $('micBtn').textContent = track.enabled ? 'Mute' : 'Unmute';
  $('micBtn').classList.toggle('active', !track.enabled);
});

$('camBtn').addEventListener('click', () => {
  const track = localStream?.getVideoTracks()[0];
  if (!track) return;
  track.enabled = !track.enabled;
  $('camBtn').textContent = track.enabled ? 'Cam off' : 'Cam on';
  $('camBtn').classList.toggle('active', !track.enabled);
});

// ---- Captions ----
function sendCaption(m) {
  if (dc?.readyState === 'open') dc.send(JSON.stringify(m));
}

function onCaptionMessage(data) {
  let m;
  try {
    m = JSON.parse(data);
  } catch {
    return;
  }
  if (m?.type === 'want') setPeerWantsCaptions(!!m.on);
  else if (m?.type === 'status' && typeof m.text === 'string') {
    captionStatus = m.text.slice(0, 160);
    renderCaptions();
  } else if (m?.type === 'text' && typeof m.text === 'string') {
    captionStatus = '';
    const text = m.text.slice(0, 500);
    if (m.final) {
      captionLines = [...captionLines, text].slice(-2);
      captionPartial = '';
    } else captionPartial = text;
    renderCaptions();
  }
}

function renderCaptions() {
  const box = $('captions');
  box.hidden = !ccOn;
  box.replaceChildren();
  if (!captionLines.length && !captionPartial) {
    const p = document.createElement('div');
    p.className = 'hint';
    p.textContent = captionStatus || 'Captions on: waiting for the other person to speak…';
    box.append(p);
    return;
  }
  for (const l of captionLines) {
    const d = document.createElement('div');
    d.className = 'old';
    d.textContent = l;
    box.append(d);
  }
  if (captionPartial) {
    const d = document.createElement('div');
    d.textContent = captionPartial;
    box.append(d);
  }
}

$('ccBtn').addEventListener('click', () => {
  ccOn = !ccOn;
  $('ccBtn').classList.toggle('active', ccOn);
  captionLines = [];
  captionPartial = '';
  renderCaptions();
  sendCaption({ type: 'want', on: ccOn });
});

// The phone transcribes on-device. This browser uses Chrome's Web Speech API,
// which sends the audio to Google's speech service.
const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;

function setPeerWantsCaptions(on) {
  peerWantsCaptions = on;
  $('captioning').hidden = !on;
  if (on) startRecognizer();
  else stopRecognizer();
}

function micEnabled() {
  return !!localStream?.getAudioTracks()[0]?.enabled;
}

function startRecognizer() {
  if (!SpeechRec || recognizer || !peerWantsCaptions || !micEnabled()) return;
  const r = new SpeechRec();
  r.lang = 'en-IN';
  r.continuous = true;
  r.interimResults = true;
  r.onresult = e => {
    for (let i = e.resultIndex; i < e.results.length; i++) {
      const res = e.results[i];
      const text = res[0].transcript.trim();
      if (text) sendCaption({ type: 'text', text: text[0].toUpperCase() + text.slice(1), final: res.isFinal });
    }
  };
  r.onerror = e => console.warn('captions:', e.error);
  // Chrome ends recognition after a while; keep it going while captions are wanted.
  r.onend = () => {
    recognizer = null;
    if (peerWantsCaptions && micEnabled()) setTimeout(startRecognizer, 300);
  };
  recognizer = r;
  try {
    r.start();
  } catch {
    recognizer = null;
  }
}

function stopRecognizer() {
  const r = recognizer;
  recognizer = null;
  if (r) {
    r.onend = null;
    r.stop();
  }
}

$('statsBtn').addEventListener('click', () => {
  $('stats').classList.toggle('visible');
  $('statsBtn').classList.toggle('active', $('stats').classList.contains('visible'));
});

$('endBtn').addEventListener('click', () => {
  ccOn = false;
  $('ccBtn').classList.remove('active');
  $('captions').hidden = true;
  socket?.emit('leave', { roomId });
  socket?.disconnect();
  socket = null;
  closePeer();
  localStream?.getTracks().forEach(t => t.stop());
  localStream = null;
  $('call').classList.remove('active');
  $('join').hidden = false;
});

// Once-a-second stats overlay, same numbers as the phone.
function startStats() {
  stopStats();
  $('stats').classList.toggle('visible', $('statsBtn').classList.contains('active'));
  let prev = null;
  statsTimer = setInterval(async () => {
    if (!pc) return;
    const report = await pc.getStats();
    let recv = 0, sent = 0, lost = 0, w, h, fps, rtt;
    report.forEach(s => {
      if (s.type === 'inbound-rtp') {
        recv += s.bytesReceived ?? 0;
        lost += s.packetsLost ?? 0;
        if (s.kind === 'video') ({ frameWidth: w, frameHeight: h, framesPerSecond: fps } = s);
      } else if (s.type === 'outbound-rtp') {
        sent += s.bytesSent ?? 0;
      } else if (s.type === 'candidate-pair' && s.nominated && s.state === 'succeeded') {
        if (typeof s.currentRoundTripTime === 'number') rtt = Math.round(s.currentRoundTripTime * 1000);
      }
    });
    const now = performance.now();
    let recvKbps = 0, sendKbps = 0;
    if (prev) {
      const secs = (now - prev.t) / 1000;
      recvKbps = Math.round(((recv - prev.recv) * 8) / 1000 / secs);
      sendKbps = Math.round(((sent - prev.sent) * 8) / 1000 / secs);
    }
    prev = { t: now, recv, sent };
    $('stats').innerHTML = [
      `↓ ${recvKbps} kbps · ↑ ${sendKbps} kbps`,
      w ? `Remote ${w}×${h} @ ${fps ?? '?'} fps` : '',
      `RTT ${rtt ?? '?'} ms · lost ${lost}`,
      `Sending: ${PRESETS[quality].label}`,
    ].filter(Boolean).join('<br>');
  }, 1000);
}

function stopStats() {
  clearInterval(statsTimer);
  statsTimer = null;
  $('stats').classList.remove('visible');
}
