import React, { useCallback, useEffect, useState } from 'react';
import { ActivityIndicator, Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

import { BenchmarkResult, LowLight } from '../lowlight';
import { colors } from '../theme';

type Props = { onBack: () => void };

// Frame budget for a smooth call: 30 fps = 33 ms, but the camera, encoder and
// colour conversion need part of it, so the model should stay well under.
const GOOD_MS = 20;
const OK_MS = 33;

function verdict(ms: number) {
  if (ms <= GOOD_MS) return { label: 'Real-time', color: colors.accent };
  if (ms <= OK_MS) return { label: 'Borderline', color: '#f5a524' };
  return { label: 'Too slow', color: colors.danger };
}

export function SpeedTestScreen({ onBack }: Props) {
  const insets = useSafeAreaInsets();
  const [running, setRunning] = useState(false);
  const [results, setResults] = useState<BenchmarkResult[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  const run = useCallback(async () => {
    setRunning(true);
    setError(null);
    setResults(null);
    try {
      setResults(await LowLight.benchmark());
    } catch (e) {
      setError(String(e));
    } finally {
      setRunning(false);
    }
  }, []);

  useEffect(() => {
    run();
  }, [run]);

  const best = (width: number) =>
    results
      ?.filter(r => r.ok && r.medianMs !== undefined && r.width === width)
      .sort((a, b) => a.medianMs! - b.medianMs!)[0];
  const full = best(640);
  const half = best(320);

  return (
    <View style={[styles.container, { paddingTop: insets.top + 16, paddingBottom: insets.bottom + 16 }]}>
      <Text style={styles.title}>AI speed test</Text>
      <Text style={styles.subtitle}>
        Low-light model (MobileIE) on this phone. Each row is the median of 30 runs. A smooth 30 fps call needs
        the AI under ~{GOOD_MS} ms.
      </Text>

      <ScrollView style={styles.list} contentContainerStyle={styles.listContent}>
        {running && (
          <View style={styles.center}>
            <ActivityIndicator color={colors.accent} />
            <Text style={styles.muted}>Testing GPU, NPU and CPU… (about 30 s)</Text>
          </View>
        )}
        {error && <Text style={styles.error}>{error}</Text>}
        {results?.map(r => {
          const v = r.ok && r.medianMs !== undefined ? verdict(r.medianMs) : null;
          return (
            <View key={`${r.backend}-${r.width}`} style={styles.row}>
              <View style={styles.rowMain}>
                <Text style={styles.backend}>{r.backend}</Text>
                <Text style={styles.muted}>
                  {r.width}×{r.height}
                </Text>
              </View>
              {r.ok ? (
                <View style={styles.rowRight}>
                  <Text style={styles.ms}>{r.medianMs!.toFixed(1)} ms</Text>
                  <Text style={[styles.verdict, { color: v!.color }]}>{v!.label}</Text>
                </View>
              ) : (
                <Text style={[styles.error, styles.rowRight]} numberOfLines={2}>
                  Not supported{r.error ? `: ${r.error}` : ''}
                </Text>
              )}
            </View>
          );
        })}
        {full && half && (
          <View style={styles.levels}>
            <Text style={styles.summaryTitle}>Enhance levels on this phone (AI time per frame)</Text>
            {[
              { name: `Full (640×480, ${full.backend})`, ms: full.medianMs! },
              { name: `Half + resize (320×240, ${half.backend})`, ms: half.medianMs! },
            ].map(l => (
              <Text key={l.name} style={styles.summary}>
                {l.name}: {l.ms.toFixed(1)} ms · <Text style={{ color: verdict(l.ms).color }}>{verdict(l.ms).label}</Text>
              </Text>
            ))}
            <Text style={styles.muted}>
              In a call, Enhance starts at Full and steps down only if the phone can't keep up.
            </Text>
          </View>
        )}
      </ScrollView>

      <View style={styles.buttons}>
        <Pressable style={styles.secondary} onPress={onBack}>
          <Text style={styles.secondaryText}>Back</Text>
        </Pressable>
        <Pressable style={[styles.primary, running && styles.disabled]} disabled={running} onPress={run}>
          <Text style={styles.primaryText}>Run again</Text>
        </Pressable>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: colors.bg, paddingHorizontal: 20 },
  title: { color: colors.text, fontSize: 26, fontWeight: '700' },
  subtitle: { color: colors.muted, fontSize: 14, marginTop: 6 },
  list: { flex: 1, marginTop: 16 },
  listContent: { gap: 8, paddingBottom: 16 },
  center: { alignItems: 'center', gap: 10, paddingVertical: 32 },
  row: {
    backgroundColor: colors.surface,
    borderRadius: 10,
    padding: 14,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 12,
  },
  rowMain: { flex: 1 },
  rowRight: { alignItems: 'flex-end', maxWidth: '55%' },
  backend: { color: colors.text, fontSize: 16, fontWeight: '600' },
  ms: { color: colors.text, fontSize: 18, fontWeight: '700', fontVariant: ['tabular-nums'] },
  verdict: { fontSize: 12, fontWeight: '600' },
  muted: { color: colors.muted, fontSize: 13 },
  error: { color: colors.danger, fontSize: 13 },
  summary: { color: colors.text, fontSize: 14, marginTop: 4 },
  summaryTitle: { color: colors.text, fontSize: 15, fontWeight: '700' },
  levels: { marginTop: 12, gap: 2 },
  buttons: { flexDirection: 'row', gap: 12 },
  primary: { flex: 1, backgroundColor: colors.accent, borderRadius: 12, paddingVertical: 14, alignItems: 'center' },
  primaryText: { color: colors.onAccent, fontWeight: '700', fontSize: 16 },
  secondary: { flex: 1, backgroundColor: colors.surface, borderRadius: 12, paddingVertical: 14, alignItems: 'center' },
  secondaryText: { color: colors.text, fontWeight: '600', fontSize: 16 },
  disabled: { opacity: 0.4 },
});
