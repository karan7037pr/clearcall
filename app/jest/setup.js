/* eslint-env jest */
// react-native-webrtc needs native code, which doesn't exist under Jest.
jest.mock('react-native-webrtc', () => ({
  RTCView: 'RTCView',
  RTCPeerConnection: jest.fn(),
  RTCIceCandidate: jest.fn(),
  RTCSessionDescription: jest.fn(),
  MediaStream: jest.fn(),
  mediaDevices: { getUserMedia: jest.fn() },
}));

// SafeAreaProvider renders nothing until it measures the screen; use the
// library's own mock so screens render in tests.
jest.mock('react-native-safe-area-context', () => require('react-native-safe-area-context/jest/mock').default);
