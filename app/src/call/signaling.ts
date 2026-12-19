// Thin wrapper around the Socket.IO connection to the signaling server.
// See server/index.js for the protocol.
import { io, Socket } from 'socket.io-client';

export type SignalData =
  | { type: 'offer' | 'answer'; sdp: string }
  | { type: 'candidate'; candidate: { candidate: string; sdpMid: string | null; sdpMLineIndex: number | null } };

export type SignalingEvents = {
  onJoined: (peers: number) => void;
  onPeerJoined: () => void;
  onPeerLeft: () => void;
  onSignal: (data: SignalData) => void;
  onRoomFull: () => void;
  onError: (message: string) => void;
};

export class Signaling {
  private socket: Socket;

  constructor(url: string, private roomId: string, events: SignalingEvents) {
    this.socket = io(url, { transports: ['websocket'], reconnectionAttempts: 5, timeout: 8000 });

    this.socket.on('connect', () => this.socket.emit('join', { roomId }));
    this.socket.on('joined', ({ peers }: { peers: number }) => events.onJoined(peers));
    this.socket.on('peer-joined', () => events.onPeerJoined());
    this.socket.on('peer-left', () => events.onPeerLeft());
    this.socket.on('signal', ({ data }: { data: SignalData }) => events.onSignal(data));
    this.socket.on('room-full', () => events.onRoomFull());
    this.socket.on('error-message', ({ message }: { message: string }) => events.onError(message));
    this.socket.on('connect_error', err => events.onError(`Can't reach server: ${err.message}`));
  }

  send(data: SignalData) {
    this.socket.emit('signal', { roomId: this.roomId, data });
  }

  close() {
    this.socket.emit('leave', { roomId: this.roomId });
    this.socket.removeAllListeners();
    this.socket.disconnect();
  }
}
