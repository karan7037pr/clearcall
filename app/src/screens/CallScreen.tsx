import React, { useState } from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { RTCView } from 'react-native-webrtc';

import { CallStatus, useCall } from '../call/useCall';
import { LowLightStats } from '../lowlight';
import { NoiseCancelStats } from '../noisecancel';
import { CaptionStats } from '../captions';
import { colors } from '../theme';

type Props = {
  serverUrl: string;
  roomId: string;
  onLeave: () => void;
};

const STATUS_TEXT: Record<CallStatus, string> = {
  starting: 'Starting camera…',
  waiting: 'Waiting for the other person to join…',
  connecting: 'Connecting…',
  connected: '',
  reconnecting: 'Connection unstable, reconnecting…',
  'room-full': 'This room already has two people.',
  error: 'Something went wrong.',
};

export function CallScreen({ serverUrl, roomId, onLeave }: Props) {
  const insets = useSafeAreaInsets();
  const call = useCall(serverUrl, roomId);
  const [showStats, setShowStats] = useState(true);
  // Tap the small video to swap it with the big one.
  const [swapped, setSwapped] = useState(false);

  const { stats } = call;
  const statusText = call.error ?? STATUS_TEXT[call.status];

  const localUrl = call.localStream && call.cameraOn ? call.localStream.toURL() : null;
  const remoteUrl = call.remoteStream ? call.remoteStream.toURL() : null;
  // Your own video can go full screen any time, even before the other person joins.
  const bigIsLocal = swapped && !!localUrl;
  const bigUrl = bigIsLocal ? localUrl : remoteUrl;
  const smallUrl = bigIsLocal ? remoteUrl : localUrl;

  return (
    <View style={styles.container}>
      {bigUrl ? (
        // `key` remounts the views on swap: Android can't change a video
        // surface's stacking order after it is on screen.
        <RTCView
          key={bigIsLocal ? 'big-local' : 'big-remote'}
          streamURL={bigUrl}
          style={StyleSheet.absoluteFill}
          objectFit="cover"
          mirror={bigIsLocal && call.frontCamera}
          zOrder={0}
        />
      ) : (
        <View style={[StyleSheet.absoluteFill, styles.placeholder]}>
          <Text style={styles.roomCode}>Room: {roomId}</Text>
        </View>
      )}

      {localUrl && (
        <Pressable
          style={[styles.localVideo, { top: insets.top + 12 }]}
          onPress={() => setSwapped(v => !v)}
          accessibilityLabel="Swap videos">
          {smallUrl ? (
            <RTCView
              key={bigIsLocal ? 'small-remote' : 'small-local'}
              streamURL={smallUrl}
              style={StyleSheet.absoluteFill}
              objectFit="cover"
              mirror={!bigIsLocal && call.frontCamera}
              zOrder={1}
            />
          ) : (
            <View style={[StyleSheet.absoluteFill, styles.placeholder]}>
              <Text style={styles.smallPlaceholderText}>Room{'\n'}{roomId}</Text>
            </View>
          )}
        </Pressable>
      )}

      {!!statusText && (
        <View style={[styles.statusBanner, { top: insets.top + 12 }]}>
          <Text style={styles.statusText}>{statusText}</Text>
        </View>
      )}

      {showStats && call.status === 'connected' && (
        <View style={[styles.stats, { top: insets.top + 12 }]}>
          <Text style={styles.statsText}>↓ {stats.recvKbps} kbps · ↑ {stats.sendKbps} kbps</Text>
          {stats.remoteWidth ? (
            <Text style={styles.statsText}>
              Remote {stats.remoteWidth}×{stats.remoteHeight} @ {stats.remoteFps ?? '?'} fps
            </Text>
          ) : null}
          <Text style={styles.statsText}>
            RTT {stats.rttMs ?? '?'} ms · lost {stats.packetsLost}
          </Text>
          {call.enhanceOn && <Text style={styles.statsText}>{enhanceStatsLine(call.lowLightStats)}</Text>}
          {call.noiseOn && <Text style={styles.statsText}>{noiseStatsLine(call.noiseStats)}</Text>}
          {call.peerWantsCaptions && <Text style={styles.statsText}>{captionStatsLine(call.captionStats)}</Text>}
        </View>
      )}

      <View style={[styles.controls, { paddingBottom: insets.bottom + 16 }]}>
        {call.peerWantsCaptions && (
          <Text style={styles.captioning}>
            {call.captionStats?.status?.startsWith('downloading')
              ? `Downloading the captions model (one time only): ${call.captionStats.status.replace(/\D/g, '')}%`
              : call.captionStats?.status === 'download failed'
              ? "Couldn't download the captions model. Check the connection to the server."
              : 'Captioning your voice for the other person (on this phone)'}
          </Text>
        )}
        {call.ccOn && (
          <View style={styles.captionBox} accessibilityLiveRegion="polite">
            {call.captionLines.length === 0 && !call.captionPartial ? (
              <Text style={styles.captionHint}>
                {call.captionStatus || 'Captions on: waiting for the other person to speak…'}
              </Text>
            ) : (
              <>
                {call.captionLines.map((l, i) => (
                  <Text key={i} style={[styles.captionText, styles.captionOld]}>
                    {l}
                  </Text>
                ))}
                {!!call.captionPartial && <Text style={styles.captionText}>{call.captionPartial}</Text>}
              </>
            )}
          </View>
        )}
        {/* Row 1: AI features + stats */}
        <View style={styles.buttonRow}>
          {call.lowLightAvailable && (
            <RoundButton label="Enhance" active={call.enhanceOn} onPress={call.toggleEnhance} />
          )}
          {call.noiseCancelAvailable && (
            <RoundButton label="Noise" active={call.noiseOn} onPress={call.toggleNoise} />
          )}
          <RoundButton label="CC" active={call.ccOn} onPress={call.toggleCaptions} />
          <RoundButton label="Stats" active={showStats} onPress={() => setShowStats(s => !s)} />
        </View>
        {/* Row 2: call controls */}
        <View style={styles.buttonRow}>
          <RoundButton label={call.micOn ? 'Mute' : 'Unmute'} active={!call.micOn} onPress={call.toggleMic} />
          <RoundButton label={call.cameraOn ? 'Cam off' : 'Cam on'} active={!call.cameraOn} onPress={call.toggleCamera} />
          <RoundButton label="Flip" onPress={call.switchCamera} />
          <RoundButton
            label={call.audioRoute === 'headset' ? 'Headset' : 'Speaker'}
            active={call.speakerOn && call.audioRoute !== 'headset'}
            onPress={call.toggleSpeaker}
          />
          <RoundButton label="End" danger onPress={onLeave} />
        </View>
      </View>
    </View>
  );
}

function enhanceStatsLine(s: LowLightStats | null) {
  if (s?.backend) {
    const size = `${s.modelWidth}×${s.modelHeight}`;
    const auto = s.autoReason ? ` (auto: ${s.autoReason})` : '';
    const fps = s.totalMs > 0 ? Math.min(30, 1000 / s.totalMs).toFixed(0) : '?';
    return (
      `Enhance ${s.level} (${s.backend} ${size}): ${s.totalMs.toFixed(1)} ms/frame (~${fps} fps), ` +
      `AI ${s.modelMs.toFixed(1)} ms on its own thread · scene ${Math.round(s.brightness * 100)}% bright → ` +
      `boost ${Math.round(s.strength * 100)}%${s.denoise ? ' · denoise on' : ''}${auto}`
    );
  }
  if (s?.error) return `Enhance error: ${s.error}`;
  return 'Enhance: starting…';
}

function noiseStatsLine(s: NoiseCancelStats | null) {
  if (!s) return 'Noise cancel: starting…';
  if (s.status !== 'on') return `Noise cancel: ${s.status}${s.error ? ` (${s.error})` : ''}`;
  if (!s.avgMs) return 'Noise cancel: on, warming up…';
  return (
    `Noise cancel (DeepFilterNet 3, ${s.sampleRate / 1000} kHz): ${s.avgMs.toFixed(1)} ms avg / ` +
    `${s.maxMs.toFixed(1)} ms max per 10 ms of audio (${Math.round(s.avgMs * 10)}% of a core) · ` +
    (s.snrDb > 5 ? 'hearing mostly voice' : s.snrDb > -5 ? 'voice + noise' : 'mostly noise / silence')
  );
}

function captionStatsLine(s: CaptionStats | null) {
  if (!s) return 'Captions for the other person: starting…';
  if (s.status !== 'on') return `Captions for the other person: ${s.status}${s.error ? ` (${s.error})` : ''}`;
  return (
    `Captions for the other person (FastConformer, on-device): ${Math.round(s.cpuShare * 100)}% of a core · ` +
    `last phrase ${s.lastPhraseS.toFixed(1)} s took ${Math.round(s.lastDecodeMs)} ms · loaded in ${Math.round(s.loadMs)} ms` +
    (s.dropped ? ` · ${s.dropped} blocks dropped` : '')
  );
}

function RoundButton({
  label,
  onPress,
  active,
  danger,
}: {
  label: string;
  onPress: () => void;
  active?: boolean;
  danger?: boolean;
}) {
  return (
    <Pressable
      onPress={onPress}
      style={[styles.roundButton, active && styles.roundButtonActive, danger && styles.roundButtonDanger]}>
      <Text style={[styles.roundButtonText, active && styles.roundButtonTextActive]}>{label}</Text>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#000' },
  placeholder: { backgroundColor: colors.bg, alignItems: 'center', justifyContent: 'center' },
  roomCode: { color: colors.muted, fontSize: 16 },
  smallPlaceholderText: { color: colors.muted, fontSize: 12, textAlign: 'center' },
  localVideo: {
    position: 'absolute',
    right: 12,
    width: 110,
    height: 160,
    borderRadius: 12,
    overflow: 'hidden',
    backgroundColor: colors.surface,
  },
  statusBanner: {
    position: 'absolute',
    left: 12,
    right: 134,
    backgroundColor: colors.overlay,
    padding: 10,
    borderRadius: 10,
  },
  statusText: { color: colors.text, fontSize: 14 },
  stats: {
    position: 'absolute',
    left: 12,
    backgroundColor: colors.overlay,
    padding: 10,
    borderRadius: 10,
    maxWidth: 230,
  },
  statsText: { color: colors.text, fontSize: 12, fontVariant: ['tabular-nums'] },
  controls: { position: 'absolute', left: 0, right: 0, bottom: 0, paddingHorizontal: 12, gap: 12 },
  captionBox: {
    alignSelf: 'stretch',
    backgroundColor: 'rgba(0,0,0,0.7)',
    borderRadius: 12,
    paddingHorizontal: 14,
    paddingVertical: 10,
    gap: 4,
  },
  captionText: { color: '#fff', fontSize: 18, lineHeight: 24, fontWeight: '600' },
  captionOld: { color: 'rgba(255,255,255,0.65)', fontSize: 16, fontWeight: '500' },
  captioning: {
    alignSelf: 'center',
    color: colors.text,
    fontSize: 12,
    backgroundColor: colors.overlay,
    borderRadius: 12,
    paddingHorizontal: 10,
    paddingVertical: 4,
    overflow: 'hidden',
  },
  captionHint: { color: colors.muted, fontSize: 14 },
  buttonRow: { flexDirection: 'row', justifyContent: 'center', gap: 14 },
  roundButton: {
    width: 60,
    height: 60,
    borderRadius: 30,
    backgroundColor: colors.overlay,
    alignItems: 'center',
    justifyContent: 'center',
  },
  roundButtonActive: { backgroundColor: colors.text },
  roundButtonDanger: { backgroundColor: colors.danger },
  roundButtonText: { color: colors.text, fontSize: 12, fontWeight: '600' },
  roundButtonTextActive: { color: colors.bg },
});
