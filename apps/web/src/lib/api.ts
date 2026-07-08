import type {
  AgentAsset,
  AgentMessage,
  AgentRun,
  AgentThread,
  Collection,
  MediaItem,
  MediaKind,
  TranscriptWord,
  VideoSummary,
} from './types';
import { APIError, isErrorResponse } from './errors';

const BASE = (import.meta.env.VITE_API_BASE_URL as string) ?? '';
const inFlightGets = new Map<string, Promise<unknown>>();

async function handleErrorResponse(res: Response) {
  let errorData;
  try {
    errorData = await res.json();
  } catch {
    throw new APIError(
      {
        error: `HTTP ${res.status}`,
        error_type: 'HTTPError',
        details: `${res.statusText}`,
      },
      res.status,
    );
  }

  if (isErrorResponse(errorData)) {
    throw new APIError(errorData.detail, res.status);
  } else {
    throw new APIError(
      {
        error: `HTTP ${res.status}`,
        error_type: 'UnknownError',
        details: `Unexpected response format`,
      },
      res.status,
    );
  }
}

async function get<T>(path: string): Promise<T> {
  const key = `${BASE}${path}`;
  const existing = inFlightGets.get(key);
  if (existing) return existing as Promise<T>;

  const request = (async () => {
    const res = await fetch(key, { credentials: 'include' });
    if (!res.ok) await handleErrorResponse(res);
    return res.json() as Promise<T>;
  })();

  inFlightGets.set(key, request);
  try {
    return await request;
  } finally {
    inFlightGets.delete(key);
  }
}

async function post<T>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    method: 'POST',
    credentials: 'include',
    headers: body !== undefined ? { 'Content-Type': 'application/json' } : {},
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  if (!res.ok) await handleErrorResponse(res);
  return res.json() as Promise<T>;
}

async function patch<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    method: 'PATCH',
    credentials: 'include',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) await handleErrorResponse(res);
  return res.json() as Promise<T>;
}

async function del(path: string): Promise<void> {
  const res = await fetch(`${BASE}${path}`, { method: 'DELETE', credentials: 'include' });
  if (!res.ok && res.status !== 204) await handleErrorResponse(res);
}

export function eventSourceUrl(path: string): string {
  return `${BASE}${path}`;
}

export const api = {
  // ── Media (video / audio / image) ─────────────────────
  listMedia: (kind?: MediaKind) =>
    get<MediaItem[]>(`/api/media${kind ? `?kind=${kind}` : ''}`),

  getBriefing: (id: string) => get<VideoSummary>(`/api/media/${id}/briefing`),

  getTranscript: (id: string) => get<TranscriptWord[]>(`/api/media/${id}/transcript`),

  getStreamUrl: (id: string) =>
    get<{ url: string; expires_in: number }>(`/api/media/${id}/stream-url`),

  uploadRequest: (
    filename: string,
    contentType: string,
    fileSizeBytes: number,
    language: string,
  ) =>
    post<{ media_id: string; presigned_url: string; s3_key: string; kind: MediaKind }>(
      '/api/media/upload',
      { filename, content_type: contentType, file_size_bytes: fileSizeBytes, language },
    ),

  uploadBatch: (
    items: { filename: string; content_type: string; language?: string }[],
  ) =>
    post<{ media_id: string; presigned_url: string; s3_key: string; kind: MediaKind }[]>(
      '/api/media/upload/batch',
      { items },
    ),

  completeUpload: (
    mediaId: string,
    s3Key: string,
    durationSec: number,
    language: string,
  ) =>
    post<{ media_id: string; status: string }>(
      `/api/media/${mediaId}/complete`,
      { s3_key: s3Key, duration_sec: durationSec, language },
    ),

  retryIngestion: (mediaId: string) =>
    post<{ media_id: string; status: string }>(`/api/media/${mediaId}/retry`),

  renameMedia: (mediaId: string, title: string) =>
    patch<MediaItem>(`/api/media/${mediaId}`, { title }),

  getMediaRuns: (mediaId: string) =>
    get<import('./types').PipelineRun[]>(`/api/media/${mediaId}/runs`),

  deleteMedia: (mediaId: string) => del(`/api/media/${mediaId}`),

  // ── Agent threads ─────────────────────────────────────
  listThreads: () => get<AgentThread[]>('/api/threads'),

  deleteThread: (threadId: string) => del(`/api/threads/${threadId}`),

  createThread: (body: {
    title?: string;
    corpus_mode?: 'library' | 'selected_media' | 'collection';
    corpus_media_ids?: string[];
    corpus_collection_id?: string | null;
    corpus_collection_ids?: string[];
  }) => post<AgentThread>('/api/threads', body),

  updateThread: (
    threadId: string,
    body: {
      title?: string;
      corpus_mode?: 'library' | 'selected_media' | 'collection';
      corpus_media_ids?: string[];
      corpus_collection_id?: string | null;
      corpus_collection_ids?: string[];
    },
  ) => patch<AgentThread>(`/api/threads/${threadId}`, body),

  listThreadMessages: (threadId: string) =>
    get<AgentMessage[]>(`/api/threads/${threadId}/messages`),

  listThreadAssets: (threadId: string) =>
    get<AgentAsset[]>(`/api/threads/${threadId}/assets`),

  // URL for an image-bearing asset's bytes (user-uploaded attachments etc.).
  assetImageUrl: (threadId: string, assetId: string) =>
    `${BASE}/api/threads/${threadId}/assets/${assetId}/image`,

  createThreadAsset: (
    threadId: string,
    body: {
      kind: string;
      title?: string;
      content_text?: string | null;
      content_parts?: unknown[];
      content_uri?: string | null;
      metadata?: Record<string, unknown>;
    },
  ) => post<AgentAsset>(`/api/threads/${threadId}/assets`, body),

  listThreadRuns: (threadId: string) =>
    get<AgentRun[]>(`/api/threads/${threadId}/runs`),

  startThreadRun: (threadId: string, message: string, assetIds: string[] = []) =>
    post<AgentRun>(`/api/threads/${threadId}/runs`, {
      message,
      asset_ids: assetIds,
    }),

  getRun: (runId: string) => get<AgentRun>(`/api/runs/${runId}`),

  cancelRun: (runId: string) =>
    post<{ run_id: string; status: string }>(`/api/runs/${runId}/cancel`),

  listRunEvents: (runId: string) =>
    get<import('./types').RunEvent[]>(`/api/runs/${runId}/events/list`),

  // ── Collections ───────────────────────────────────────
  listCollections: () => get<Collection[]>('/api/collections'),

  getCollection: (collectionId: string) =>
    get<Collection>(`/api/collections/${collectionId}`),

  createCollection: (body: { name: string; description?: string }) =>
    post<Collection>('/api/collections', body),

  updateCollection: (
    collectionId: string,
    body: { name?: string; description?: string; cover_media_id?: string | null },
  ) => patch<Collection>(`/api/collections/${collectionId}`, body),

  deleteCollection: (collectionId: string) => del(`/api/collections/${collectionId}`),

  addMediaToCollection: (collectionId: string, mediaId: string) =>
    post<{ collection_id: string; media_id: string }>(
      `/api/collections/${collectionId}/media`,
      { media_id: mediaId },
    ),

  removeMediaFromCollection: (collectionId: string, mediaId: string) =>
    del(`/api/collections/${collectionId}/media/${mediaId}`),
};
