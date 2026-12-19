/**
 * ClearCall: one-to-one video calls that stay clear on weak internet.
 *
 * Phase 1: a plain WebRTC call plus a "weak network" mode (240p, 150 kbps)
 * that we will later improve with on-device AI upscaling.
 *
 * @format
 */

import React, { useState } from 'react';
import { StatusBar } from 'react-native';
import { SafeAreaProvider } from 'react-native-safe-area-context';

import { CallScreen } from './src/screens/CallScreen';
import { HomeScreen } from './src/screens/HomeScreen';
import { SpeedTestScreen } from './src/screens/SpeedTestScreen';

type Route = { name: 'home' } | { name: 'speed' } | { name: 'call'; serverUrl: string; roomId: string };

function App() {
  const [route, setRoute] = useState<Route>({ name: 'home' });

  return (
    <SafeAreaProvider>
      <StatusBar barStyle="light-content" />
      {route.name === 'home' ? (
        <HomeScreen
          onJoin={(serverUrl, roomId) => setRoute({ name: 'call', serverUrl, roomId })}
          onSpeedTest={() => setRoute({ name: 'speed' })}
        />
      ) : route.name === 'speed' ? (
        <SpeedTestScreen onBack={() => setRoute({ name: 'home' })} />
      ) : (
        <CallScreen serverUrl={route.serverUrl} roomId={route.roomId} onLeave={() => setRoute({ name: 'home' })} />
      )}
    </SafeAreaProvider>
  );
}

export default App;
