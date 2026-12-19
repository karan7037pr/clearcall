// useCall: everything needed for a one-to-one WebRTC call.
//
// Flow:
//  1. Ask for camera/mic permission and open the camera.
//  2. Connect to the signaling server and join the room.
//  3. The first person in the room waits. When the second joins, the first
//     one ("caller") creates an offer; the second answers.
//  4. Both sides swap ICE candidates until a direct connection is found.
//  5. Video/audio then flow phone-to-phone; the server is no longer involved.
import { useCallback, useEffect, useRef, useState } from 'react';
import { PermissionsAndroid, Platform } from 'react-native';
import {
  mediaDevices,
  MediaStream,
  RTCIceCandidate,
  RTCPeerConnection,
  RTCSessionDescription,
} from 'react-native-webrtc';

import { CAPTURE, ICE_SERVERS, QUALITY_PRESETS, QualityMode } from '../config';
import { ENHANCE_EFFECT, LowLight, lowLightAvailable, LowLightStats } from '../lowlight';
import { AudioRoute, AudioRouteName, KeepAwake } from '../audioroute';
import { NoiseCancel, noiseCancelAvailable, NoiseCancelStats } from '../noisecancel';
import { CaptionMessage, CaptionsEngine, captionStatusForPeer, captionsEngineAvailable, CaptionStats, parseCaptionMessage } from '../captions';
import { Signaling, SignalData } from './signaling';

export type CallStatus =
  | 'starting'
  | 'waiting' // in the room, nobody else yet
  | 'connecting'
  | 'connected'
  | 'reconnecting'
  | 'room-full'
  | 'error';

export type CallStats = {
  recvKbps: number; // total received (video + audio)
  sendKbps: number; // total sent
  remoteWidth?: number;
  remoteHeight?: number;
  remoteFps?: number;
  packetsLost: number;
  rttMs?: number;
};

const EMPTY_STATS: CallStats = { recvKbps: 0, sendKbps: 0, packetsLost: 0 };

async function requestPermissions(): Promise<boolean> {
  if (Platform.OS !== 'android') return true;
  const result = await PermissionsAndroid.requestMultiple([
    PermissionsAndroid.PERMISSIONS.CAMERA,
    PermissionsAndroid.PERMISSIONS.RECORD_AUDIO,
  ]);
  return Object.values(result).every(r => r === PermissionsAndroid.RESULTS.GRANTED);
}

export function useCall(signalingUrl: string, roomId: string) {
  const [status, setStatus] = useState<CallStatus>('starting');
  const [error, setError] = useState<string | null>(null);
  const [localStream, setLocalStream] = useState<MediaStream | null>(null);
  const [remoteStream, setRemoteStream] = useState<MediaStream | null>(null);
  const [micOn, setMicOn] = useState(true);
  const [cameraOn, setCameraOn] = useState(true);
  const [frontCamera, setFrontCamera] = useState(true);
  const [quality, setQuality] = useState<QualityMode>('normal');
  const [stats, setStats] = useState<CallStats>(EMPTY_STATS);
  const [enhanceOn, setEnhanceOn] = useState(false);
  const [lowLightStats, setLowLightStats] = useState<LowLightStats | null>(null);
  const [noiseOn, setNoiseOn] = useState(false);
  const [speakerOn, setSpeakerOn] = useState(true); // video calls: hands-free by default
  const [audioRoute, setAudioRoute] = useState<AudioRouteName>('default');
  const [noiseStats, setNoiseStats] = useState<NoiseCancelStats | null>(null);
  // Captions: ccOn = we want to READ the other person's words.
  const [ccOn, setCcOn] = useState(false);
  const [captionLines, setCaptionLines] = useState<string[]>([]); // finished sentences (last few)
  const [captionPartial, setCaptionPartial] = useState('');
  const [captionStatus, setCaptionStatus] = useState(''); // from the other side, e.g. downloading
  const [peerWantsCaptions, setPeerWantsCaptions] = useState(false);
  const [captionStats, setCaptionStats] = useState<CaptionStats | null>(null);
  const ccOnRef = useRef(false);
  const dcRef = useRef<any>(null);
  const sendCaption = useCallback((m: CaptionMessage) => {
    const dc = dcRef.current;
    if (dc && dc.readyState === 'open') dc.send(JSON.stringify(m));
  }, []);

  const pcRef = useRef<RTCPeerConnection | null>(null);
  const localRef = useRef<MediaStream | null>(null);
  const signalingRef = useRef<Signaling | null>(null);
  const pendingCandidates = useRef<RTCIceCandidate[]>([]);
  const qualityRef = useRef<QualityMode>('normal');

  // Apply the bitrate/resolution limits of the current quality mode to the
  // outgoing video. This is how we simulate (and later fix) a weak network.
  const applyQuality = useCallback(async (mode: QualityMode) => {
    const pc = pcRef.current;
    if (!pc) return;
    const preset = QUALITY_PRESETS[mode];
    for (const sender of pc.getSenders()) {
      if (sender.track?.kind !== 'video') continue;
      const params = sender.getParameters();
      const enc = params.encodings?.[0];
      if (!enc) continue;
      enc.maxBitrate = preset.maxBitrate ?? null;
      enc.scaleResolutionDownBy = preset.scaleResolutionDownBy;
      enc.maxFramerate = preset.maxFramerate ?? null;
      try {
        await sender.setParameters(params);
      } catch (e) {
        console.warn('setParameters failed', e);
      }
    }
  }, []);

  useEffect(() => {
    let cancelled = false;

    const closePeer = () => {
      dcRef.current = null;
      setPeerWantsCaptions(false);
      pcRef.current?.close();
      pcRef.current = null;
      pendingCandidates.current = [];
      setRemoteStream(null);
      setStats(EMPTY_STATS);
    };

    const createPeer = () => {
      closePeer();
      const pc = new RTCPeerConnection({ iceServers: ICE_SERVERS });
      pcRef.current = pc;

      localRef.current?.getTracks().forEach(track => pc.addTrack(track, localRef.current!));

      // Captions channel. Negotiated (same id on both sides), so it needs no extra signaling.
      const dc = (pc as any).createDataChannel('captions', { negotiated: true, id: 0, ordered: true });
      dcRef.current = dc;
      dc.addEventListener('open', () => {
        if (ccOnRef.current) sendCaption({ type: 'want', on: true });
      });
      dc.addEventListener('message', (e: { data: unknown }) => {
        const m = parseCaptionMessage(e.data);
        if (!m) return;
        if (m.type === 'want') {
          setPeerWantsCaptions(m.on);
        } else if (m.type === 'status') {
          setCaptionStatus(m.text);
        } else if (m.final) {
          setCaptionStatus('');
          setCaptionLines(lines => [...lines, m.text].slice(-2));
          setCaptionPartial('');
        } else {
          setCaptionStatus('');
          setCaptionPartial(m.text);
        }
      });

      pc.addEventListener('icecandidate', event => {
        if (!event.candidate) return;
        const { candidate, sdpMid, sdpMLineIndex } = event.candidate;
        signalingRef.current?.send({
          type: 'candidate',
          candidate: { candidate, sdpMid: sdpMid ?? null, sdpMLineIndex: sdpMLineIndex ?? null },
        });
      });

      pc.addEventListener('track', event => {
        const stream = event.streams?.[0];
        if (stream) setRemoteStream(stream);
      });

      pc.addEventListener('connectionstatechange', () => {
        switch (pc.connectionState) {
          case 'connected':
            setStatus('connected');
            applyQuality(qualityRef.current);
            break;
          case 'disconnected':
            setStatus('reconnecting');
            break;
          case 'failed':
            setStatus('error');
            setError('Connection failed. Both phones may need to be on the same Wi-Fi until a TURN server is added.');
            break;
        }
      });

      return pc;
    };

    const flushCandidates = async (pc: RTCPeerConnection) => {
      for (const c of pendingCandidates.current) await pc.addIceCandidate(c);
      pendingCandidates.current = [];
    };

    const handleSignal = async (data: SignalData) => {
      try {
        if (data.type === 'offer') {
          const pc = createPeer();
          setStatus('connecting');
          await pc.setRemoteDescription(new RTCSessionDescription(data));
          await flushCandidates(pc);
          const answer = await pc.createAnswer();
          await pc.setLocalDescription(answer);
          signalingRef.current?.send({ type: 'answer', sdp: answer.sdp });
        } else if (data.type === 'answer') {
          const pc = pcRef.current;
          if (!pc) return;
          await pc.setRemoteDescription(new RTCSessionDescription(data));
          await flushCandidates(pc);
        } else if (data.type === 'candidate') {
          const candidate = new RTCIceCandidate(data.candidate);
          const pc = pcRef.current;
          if (pc?.remoteDescription) await pc.addIceCandidate(candidate);
          else pendingCandidates.current.push(candidate);
        }
      } catch (e) {
        console.warn('signal handling failed', e);
      }
    };

    const startAsCaller = async () => {
      try {
        const pc = createPeer();
        setStatus('connecting');
        const offer = await pc.createOffer({});
        await pc.setLocalDescription(offer);
        signalingRef.current?.send({ type: 'offer', sdp: offer.sdp });
      } catch (e) {
        console.warn('createOffer failed', e);
      }
    };

    (async () => {
      if (!(await requestPermissions())) {
        setStatus('error');
        setError('Camera and microphone permission are needed for calls.');
        return;
      }
      try {
        const stream = await mediaDevices.getUserMedia({
          audio: true,
          video: { width: CAPTURE.width, height: CAPTURE.height, frameRate: CAPTURE.frameRate, facingMode: 'user' },
        });
        if (cancelled) {
          stream.getTracks().forEach(t => t.stop());
          stream.release();
          return;
        }
        localRef.current = stream;
        setLocalStream(stream);
      } catch (e) {
        setStatus('error');
        setError(`Could not open camera/microphone: ${String(e)}`);
        return;
      }

      signalingRef.current = new Signaling(signalingUrl, roomId, {
        onJoined: peers => setStatus(peers === 0 ? 'waiting' : 'connecting'),
        onPeerJoined: startAsCaller,
        onPeerLeft: () => {
          closePeer();
          setStatus('waiting');
        },
        onSignal: handleSignal,
        onRoomFull: () => setStatus('room-full'),
        onError: message => {
          setError(message);
          setStatus(s => (s === 'starting' ? 'error' : s));
        },
      });
    })();

    return () => {
      cancelled = true;
      signalingRef.current?.close();
      signalingRef.current = null;
      closePeer();
      localRef.current?.getTracks().forEach(t => t.stop());
      localRef.current?.release();
      localRef.current = null;
    };
  }, [signalingUrl, roomId, applyQuality, sendCaption]);

  // Poll WebRTC stats once a second for the on-screen overlay.
  useEffect(() => {
    if (status !== 'connected') return;
    let prev: { t: number; recv: number; sent: number } | null = null;

    const timer = setInterval(async () => {
      const pc = pcRef.current;
      if (!pc) return;
      const report = await pc.getStats();
      let recv = 0;
      let sent = 0;
      let packetsLost = 0;
      const next: CallStats = { ...EMPTY_STATS };

      report.forEach((s: any) => {
        if (s.type === 'inbound-rtp') {
          recv += s.bytesReceived ?? 0;
          packetsLost += s.packetsLost ?? 0;
          if (s.kind === 'video') {
            next.remoteWidth = s.frameWidth;
            next.remoteHeight = s.frameHeight;
            next.remoteFps = s.framesPerSecond;
          }
        } else if (s.type === 'outbound-rtp') {
          sent += s.bytesSent ?? 0;
        } else if (s.type === 'candidate-pair' && s.nominated && s.state === 'succeeded') {
          if (typeof s.currentRoundTripTime === 'number') next.rttMs = Math.round(s.currentRoundTripTime * 1000);
        }
      });

      const now = Date.now();
      if (prev) {
        const secs = (now - prev.t) / 1000;
        next.recvKbps = Math.round(((recv - prev.recv) * 8) / 1000 / secs);
        next.sendKbps = Math.round(((sent - prev.sent) * 8) / 1000 / secs);
      }
      next.packetsLost = packetsLost;
      prev = { t: now, recv, sent };
      setStats(next);
    }, 1000);

    return () => clearInterval(timer);
  }, [status]);

  const toggleMic = useCallback(() => {
    const track = localRef.current?.getAudioTracks()[0];
    if (!track) return;
    track.enabled = !track.enabled;
    setMicOn(track.enabled);
  }, []);

  const toggleCamera = useCallback(() => {
    const track = localRef.current?.getVideoTracks()[0];
    if (!track) return;
    track.enabled = !track.enabled;
    setCameraOn(track.enabled);
  }, []);

  const switchCamera = useCallback(async () => {
    const track = localRef.current?.getVideoTracks()[0];
    if (!track) return;
    const facingMode = frontCamera ? 'environment' : 'user';
    try {
      await track.applyConstraints({ facingMode });
    } catch {
      track._switchCamera(); // older API, same effect
    }
    setFrontCamera(!frontCamera);
  }, [frontCamera]);

  // Enhance: AI-brightens our own camera on this phone before sending.
  const toggleEnhance = useCallback(() => {
    const track = localRef.current?.getVideoTracks()[0];
    if (!track || !lowLightAvailable) return;
    const next = !enhanceOn;
    if (next) LowLight.configure('auto', 'full');
    track._setVideoEffects(next ? [ENHANCE_EFFECT] : []);
    setEnhanceOn(next);
    setLowLightStats(null);
  }, [enhanceOn]);

  useEffect(() => {
    if (!enhanceOn) return;
    const timer = setInterval(async () => setLowLightStats(await LowLight.getStats()), 1000);
    return () => clearInterval(timer);
  }, [enhanceOn]);

  // Noise cancel: AI removes background noise from our mic before sending.
  const toggleNoise = useCallback(() => {
    if (!noiseCancelAvailable) return;
    const next = !noiseOn;
    NoiseCancel.setEnabled(next);
    setNoiseOn(next);
    setNoiseStats(null);
  }, [noiseOn]);

  useEffect(() => {
    if (!noiseOn) return;
    const timer = setInterval(async () => setNoiseStats(await NoiseCancel.getStats()), 1000);
    return () => clearInterval(timer);
  }, [noiseOn]);

  // The mic hook is app-wide: switch it off when the call screen goes away.
  useEffect(
    () => () => {
      NoiseCancel.setEnabled(false);
    },
    [],
  );

  // Loudspeaker vs earpiece (headphones always win).
  useEffect(() => {
    AudioRoute.setSpeaker(speakerOn).then(setAudioRoute).catch(() => {});
  }, [speakerOn]);
  useEffect(() => () => AudioRoute.reset(), []);

  // Don't let the screen sleep during a call.
  useEffect(() => {
    KeepAwake.set(true);
    return () => KeepAwake.set(false);
  }, []);
  const toggleSpeaker = useCallback(() => setSpeakerOn(s => !s), []);

  // --- Captions ---
  const toggleCaptions = useCallback(() => {
    const next = !ccOnRef.current;
    ccOnRef.current = next;
    setCcOn(next);
    setCaptionLines([]);
    setCaptionPartial('');
    setCaptionStatus('');
    sendCaption({ type: 'want', on: next });
  }, [sendCaption]);

  // Transcribe OUR mic only while the other person asked for captions.
  useEffect(() => {
    if (!peerWantsCaptions || !captionsEngineAvailable) return;
    const off = CaptionsEngine.onText((text, final) => sendCaption({ type: 'text', text, final }));
    CaptionsEngine.start(signalingUrl);
    let told = '';
    const timer = setInterval(async () => {
      const s = await CaptionsEngine.getStats();
      setCaptionStats(s);
      const note = captionStatusForPeer(s?.status); // downloading / loading / failed
      if (note !== told) {
        told = note;
        sendCaption({ type: 'status', text: note });
      }
    }, 1000);
    return () => {
      off();
      clearInterval(timer);
      CaptionsEngine.stop();
      setCaptionStats(null);
    };
  }, [peerWantsCaptions, sendCaption, signalingUrl]);

  // Muted means muted: no transcription either.
  useEffect(() => {
    CaptionsEngine.setPaused(!micOn);
  }, [micOn]);

  const changeQuality = useCallback(
    (mode: QualityMode) => {
      qualityRef.current = mode;
      setQuality(mode);
      applyQuality(mode);
    },
    [applyQuality],
  );

  return {
    status,
    error,
    localStream,
    remoteStream,
    micOn,
    cameraOn,
    frontCamera,
    quality,
    stats,
    lowLightAvailable,
    enhanceOn,
    lowLightStats,
    toggleEnhance,
    noiseCancelAvailable,
    noiseOn,
    noiseStats,
    toggleNoise,
    speakerOn,
    audioRoute,
    toggleSpeaker,
    ccOn,
    captionLines,
    captionPartial,
    captionStatus,
    peerWantsCaptions,
    captionStats,
    toggleCaptions,
    toggleMic,
    toggleCamera,
    switchCamera,
    changeQuality,
  };
}
