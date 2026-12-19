// ClearCall signaling server.
//
// WebRTC sends audio/video directly between the two phones, but the phones
// first need a way to find each other and swap connection details
// (an "offer", an "answer" and network "ICE candidates"). This server only
// relays those small messages; no audio or video ever passes through it.
//
// Protocol (Socket.IO events):
//   client -> server  join   { roomId }
//   server -> client  joined { roomId, peers }       peers already in the room
//   server -> client  room-full { roomId }
//   server -> client  peer-joined { peerId }         sent to the peer already waiting;
//                                                    that peer creates the offer
//   client -> server  signal { roomId, data }        offer / answer / candidate
//   server -> client  signal { from, data }          relayed to the other peer
//   client -> server  leave  { roomId }
//   server -> client  peer-left { peerId }

import { createReadStream } from 'node:fs';
import { readFile, stat } from 'node:fs/promises';
import { createServer } from 'node:http';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Server } from 'socket.io';

const PORT = Number(process.env.PORT ?? 3000);
const MAX_PEERS_PER_ROOM = 2; // one-to-one calls only for now

// The laptop web client (public/), so one phone can call a browser.
const PUBLIC_DIR = join(dirname(fileURLToPath(import.meta.url)), 'public');
const STATIC_FILES = {
  '/': ['index.html', 'text/html; charset=utf-8'],
  '/client.js': ['client.js', 'text/javascript; charset=utf-8'],
};

// AI models the phone app downloads the first time it needs them (models/,
// not in git). Only these exact files are served.
const MODELS_DIR = join(dirname(fileURLToPath(import.meta.url)), 'models');
const MODEL_FILES = new Set([
  'asr-fastconformer-en/encoder.int8.onnx',
  'asr-fastconformer-en/decoder.int8.onnx',
  'asr-fastconformer-en/joiner.int8.onnx',
  'asr-fastconformer-en/tokens.txt',
  'asr-fastconformer-en/NOTICE.txt',
]);

async function serveModel(name, res) {
  const file = join(MODELS_DIR, name);
  try {
    const { size } = await stat(file);
    res.writeHead(200, {
      'Content-Type': 'application/octet-stream',
      'Content-Length': size,
      'Cache-Control': 'public, max-age=86400',
    });
    createReadStream(file).pipe(res);
  } catch {
    res.writeHead(404);
    res.end('Model not on this server (copy it into server/models/)');
  }
}

const httpServer = createServer(async (req, res) => {
  const path = new URL(req.url ?? '/', 'http://x').pathname;

  if (path === '/health') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ ok: true, rooms: roomCount() }));
    return;
  }

  if (path.startsWith('/models/') && MODEL_FILES.has(path.slice('/models/'.length))) {
    await serveModel(path.slice('/models/'.length), res);
    return;
  }

  const file = STATIC_FILES[path];
  if (file) {
    try {
      const body = await readFile(join(PUBLIC_DIR, file[0]));
      res.writeHead(200, { 'Content-Type': file[1], 'Cache-Control': 'no-store' });
      res.end(body);
    } catch {
      res.writeHead(500);
      res.end('Could not read file');
    }
    return;
  }

  res.writeHead(404);
  res.end();
});

const io = new Server(httpServer, { cors: { origin: '*' } });

function roomSize(roomId) {
  return io.sockets.adapter.rooms.get(roomId)?.size ?? 0;
}

function roomCount() {
  // Socket.IO also keeps a private room per socket id; count only real rooms.
  let n = 0;
  for (const [id, members] of io.sockets.adapter.rooms) {
    if (!members.has(id)) n += 1;
  }
  return n;
}

function isValidRoomId(roomId) {
  return typeof roomId === 'string' && /^[A-Za-z0-9_-]{3,32}$/.test(roomId);
}

io.on('connection', socket => {
  log('connected', socket.id);

  socket.on('join', ({ roomId } = {}) => {
    if (!isValidRoomId(roomId)) {
      socket.emit('error-message', { message: 'Invalid room code' });
      return;
    }
    if (socket.rooms.has(roomId)) return; // already in it

    const peers = roomSize(roomId);
    if (peers >= MAX_PEERS_PER_ROOM) {
      socket.emit('room-full', { roomId });
      return;
    }

    socket.join(roomId);
    socket.data.roomId = roomId;
    socket.emit('joined', { roomId, peers });
    socket.to(roomId).emit('peer-joined', { peerId: socket.id });
    log('join', socket.id, roomId, `(${peers + 1}/${MAX_PEERS_PER_ROOM})`);
  });

  socket.on('signal', ({ roomId, data } = {}) => {
    if (!roomId || !socket.rooms.has(roomId) || !data) return;
    socket.to(roomId).emit('signal', { from: socket.id, data });
  });

  socket.on('leave', ({ roomId } = {}) => {
    if (!roomId || !socket.rooms.has(roomId)) return;
    socket.leave(roomId);
    socket.data.roomId = undefined;
    socket.to(roomId).emit('peer-left', { peerId: socket.id });
    log('leave', socket.id, roomId);
  });

  socket.on('disconnecting', () => {
    const { roomId } = socket.data;
    if (roomId) socket.to(roomId).emit('peer-left', { peerId: socket.id });
  });

  socket.on('disconnect', reason => log('disconnected', socket.id, reason));
});

function log(...args) {
  console.log(new Date().toISOString(), ...args);
}

httpServer.listen(PORT, () => {
  log(`ClearCall signaling server on port ${PORT}`);
});
