import React, { useState } from 'react';
import { KeyboardAvoidingView, Platform, Pressable, StyleSheet, Text, TextInput, View } from 'react-native';

import { DEFAULT_SIGNALING_URL } from '../config';
import { lowLightAvailable } from '../lowlight';
import { colors } from '../theme';

type Props = {
  onJoin: (serverUrl: string, roomId: string) => void;
  onSpeedTest?: () => void;
};

function randomRoomCode() {
  const chars = 'abcdefghjkmnpqrstuvwxyz23456789';
  let code = '';
  for (let i = 0; i < 6; i++) code += chars[Math.floor(Math.random() * chars.length)];
  return code;
}

export function HomeScreen({ onJoin, onSpeedTest }: Props) {
  const [serverUrl, setServerUrl] = useState(DEFAULT_SIGNALING_URL);
  const [roomId, setRoomId] = useState('');

  const validRoom = /^[A-Za-z0-9_-]{3,32}$/.test(roomId);
  const canJoin = validRoom && /^https?:\/\/.+/.test(serverUrl);

  return (
    <KeyboardAvoidingView style={styles.container} behavior={Platform.OS === 'ios' ? 'padding' : undefined}>
      <Text style={styles.title}>ClearCall</Text>
      <Text style={styles.subtitle}>Video calls that stay clear on weak internet</Text>

      <View style={styles.form}>
        <Text style={styles.label}>Room code</Text>
        <View style={styles.row}>
          <TextInput
            style={[styles.input, styles.flex]}
            value={roomId}
            onChangeText={setRoomId}
            placeholder="e.g. abc123"
            placeholderTextColor={colors.muted}
            autoCapitalize="none"
            autoCorrect={false}
          />
          <Pressable style={styles.secondaryButton} onPress={() => setRoomId(randomRoomCode())}>
            <Text style={styles.secondaryButtonText}>New</Text>
          </Pressable>
        </View>
        <Text style={styles.hint}>Both phones enter the same code to connect.</Text>

        <Text style={[styles.label, styles.spaced]}>Signaling server</Text>
        <TextInput
          style={styles.input}
          value={serverUrl}
          onChangeText={setServerUrl}
          autoCapitalize="none"
          autoCorrect={false}
          keyboardType="url"
        />
        <Text style={styles.hint}>Filled in from the computer this app loaded from. Over Wi-Fi: http://&lt;your PC's IP&gt;:3000</Text>

        <Pressable
          style={[styles.joinButton, !canJoin && styles.disabled]}
          disabled={!canJoin}
          onPress={() => onJoin(serverUrl.trim(), roomId.trim())}>
          <Text style={styles.joinButtonText}>Join call</Text>
        </Pressable>

        {onSpeedTest && lowLightAvailable && (
          <Pressable style={styles.linkButton} onPress={onSpeedTest}>
            <Text style={styles.secondaryButtonText}>Test AI speed on this phone</Text>
          </Pressable>
        )}
      </View>
    </KeyboardAvoidingView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: colors.bg, padding: 24, justifyContent: 'center' },
  title: { color: colors.text, fontSize: 34, fontWeight: '700' },
  subtitle: { color: colors.muted, fontSize: 15, marginTop: 6, marginBottom: 32 },
  form: { gap: 8 },
  label: { color: colors.text, fontSize: 14, fontWeight: '600' },
  spaced: { marginTop: 16 },
  row: { flexDirection: 'row', gap: 8 },
  flex: { flex: 1 },
  input: {
    backgroundColor: colors.surface,
    color: colors.text,
    borderRadius: 10,
    paddingHorizontal: 14,
    paddingVertical: 12,
    fontSize: 16,
  },
  hint: { color: colors.muted, fontSize: 12 },
  secondaryButton: { backgroundColor: colors.surface, borderRadius: 10, paddingHorizontal: 16, justifyContent: 'center' },
  secondaryButtonText: { color: colors.accent, fontWeight: '600' },
  joinButton: { backgroundColor: colors.accent, borderRadius: 12, paddingVertical: 16, alignItems: 'center', marginTop: 28 },
  joinButtonText: { color: colors.onAccent, fontSize: 17, fontWeight: '700' },
  disabled: { opacity: 0.4 },
  linkButton: { alignItems: 'center', paddingVertical: 14, marginTop: 4 },
});
