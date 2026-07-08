export type VideoStatus =
  | 'pending' | 'uploading' | 'processing' | 'transcribing'
  | 'extracting_frames' | 'segmenting' | 'embedding' | 'video_summary'
  | 'ready' | 'failed';

export type MediaKind = 'video' | 'audio' | 'image';

export interface MediaItem {
  id: string;
  kind: MediaKind;
  title: string;
  s3_key: string;
  duration_sec: number;  // 0 for images
  language: string | null;  // null for images
  status: VideoStatus;
  error_message: string | null;  // failure reason when status === 'failed'
  user_id: string | null;
  thumbnail_url?: string | null;
  created_at: string;
  updated_at: string;
}

export interface TranscriptWord {
  media_id: string;
  word: string;
  start_sec: number;
  end_sec: number;
}

export interface PipelineRun {
  id: string;
  media_id: string;
  status: string;
  current_stage: string | null;
  error_message: string | null;
  stages_run: string[];
  started_at: string;
  completed_at: string | null;
}

export interface Chapter {
  start_sec: number;
  end_sec: number;
  title: string;
  gist: string;
}

export interface VideoSummary {
  id: string;
  media_id: string;
  global_summary: string;
  duration_sec: number;
  chapters: Chapter[];
  created_at: string;
}

// Ingestion progress SSE
export interface IngestionProgress {
  status: string;
  stage: string;
  message: string;
}

export interface Collection {
  id: string;
  name: string;
  description: string;
  user_id: string | null;
  cover_media_id: string | null;
  media_count: number;
  media_ids: string[];
  created_at: string;
  updated_at: string;
}

export interface AgentThread {
  id: string;
  title: string;
  user_id: string | null;
  corpus_mode: 'library' | 'selected_media' | 'collection';
  corpus_media_ids: string[];
  corpus_collection_id: string | null;
  corpus_collection_ids: string[];
  status: 'idle' | 'busy';
  active_run_id: string | null;
  busy_since: string | null;
  compaction_cursor_message_id: string | null;
  summary_content: string | null;
  summary_updated_at: string | null;
  total_input_tokens: number;
  total_output_tokens: number;
  message_count: number | null;
  created_at: string;
  updated_at: string;
}

export interface AgentMessage {
  id: string;
  thread_id: string;
  run_id: string;
  sequence_number: number;
  role: string;
  content: string | null;
  content_parts: unknown[];
  asset_ids: string[];
  tool_name: string | null;
  tool_call_id: string | null;
  child_run_id: string | null;
  token_count_estimate: number | null;
  metadata: Record<string, unknown>;
  user_id: string | null;
  created_at: string;
}

export interface AgentAsset {
  id: string;
  thread_id: string;
  produced_by_run_id: string | null;
  visibility: string;
  kind: string;
  title: string;
  content_uri: string | null;
  metadata: Record<string, unknown>;
  status: string;
  user_id: string | null;
  created_at: string;
  updated_at: string;
}

export interface AgentRun {
  id: string;
  thread_id: string;
  parent_run_id: string | null;
  agent_role: string;
  status: string;
  scope_snapshot: Record<string, unknown>;
  local_state?: Record<string, unknown>;
  input_tokens: number | null;
  output_tokens: number | null;
  error_message: string | null;
  user_id: string | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface RunEvent {
  id: string;
  run_id: string;
  sequence_number: number;
  event_type: string;
  payload: Record<string, unknown>;
  created_at: string;
}
