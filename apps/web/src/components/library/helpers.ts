import { parseUTC } from '@/lib/format';

export function fmtDuration(sec: number) {
  if (!sec) return '--:--';
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60).toString().padStart(2, '0');
  return `${m}:${s}`;
}

export function timeAgo(dateStr: string) {
  const diff = Date.now() - parseUTC(dateStr).getTime();
  const m = Math.floor(diff / 60_000);
  if (m < 1) return 'just now';
  if (m < 60) return `${m}m ago`;
  const h = Math.floor(m / 60);
  if (h < 24) return `${h}h ago`;
  return `${Math.floor(h / 24)}d ago`;
}

export function fmtSec(sec: number) {
  const total = Math.max(0, Math.floor(sec));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h > 0)
    return `${h}:${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`;
  return `${m}:${s.toString().padStart(2, '0')}`;
}

export const STAGE_LABELS: Record<string, string> = {
  // IngestionStatus values (MediaCard counter + status label)
  pending: 'Pending',
  uploading: 'Uploading',
  processing: 'Processing',
  transcribing: 'Transcribing audio',
  extracting_frames: 'Extracting frames',
  segmenting: 'Segmenting & enriching',
  embedding: 'Embedding',
  video_summary: 'Building summary',
  ready: 'Ready',
  failed: 'Failed',
  // Pipeline stage names (LogsModal chips)
  transcode: 'Transcode',
  asr: 'ASR',
  frames: 'Frames',
  caption: 'Caption',
};

// Processing stages only — excludes pre-processing states so the counter reads "1/6" not "3/8"
export const STAGE_ORDER = [
  'processing',
  'transcribing',
  'extracting_frames',
  'segmenting',
  'embedding',
  'video_summary',
] as const;

export const STAGE_PROGRESS: Record<string, number> = {
  pending: 2,
  uploading: 8,
  processing: 15,
  transcribing: 28,
  extracting_frames: 46,
  segmenting: 64,
  embedding: 82,
  video_summary: 92,
};

const TERMINAL = new Set(['ready', 'failed', 'pending']);
export function isProcessing(status: string) {
  return !TERMINAL.has(status);
}
