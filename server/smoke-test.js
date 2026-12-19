// Quick check of the signaling flow with two fake clients.
// Run: npm test   (starts the server on a random port, then exits)
import { spawn } from 'node:child_process';
import { io } from 'socket.io-client';

const PORT = 3999;
const server = spawn(process.execPath, ['index.js'], { env: { ...process.env, PORT: String(PORT) } });
await new Promise(r => server.stdout.once('data', r));

const url = `http://localhost:${PORT}`;
const room = 'test-room';
const a = io(url), b = io(url), c = io(url);
const once = (s, ev) => new Promise(r => s.once(ev, r));
const fail = msg => { console.error('FAIL:', msg); cleanup(1); };
const cleanup = code => { a.close(); b.close(); c.close(); server.kill(); process.exit(code); };
setTimeout(() => fail('timeout'), 5000);

a.emit('join', { roomId: room });
const aJoined = await once(a, 'joined');
if (aJoined.peers !== 0) fail('first peer should see 0 peers');

const peerJoined = once(a, 'peer-joined');
b.emit('join', { roomId: room });
const bJoined = await once(b, 'joined');
if (bJoined.peers !== 1) fail('second peer should see 1 peer');
await peerJoined;

c.emit('join', { roomId: room });
await once(c, 'room-full');

const gotSignal = once(b, 'signal');
a.emit('signal', { roomId: room, data: { type: 'offer', sdp: 'x' } });
const sig = await gotSignal;
if (sig.data.type !== 'offer') fail('signal not relayed');

const left = once(b, 'peer-left');
a.emit('leave', { roomId: room });
await left;

console.log('PASS: join, room-full, signal relay, leave');
cleanup(0);
