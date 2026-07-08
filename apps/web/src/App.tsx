import { ChangeEvent, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Group, Panel, Separator } from 'react-resizable-panels';
import { ChatPanel } from '@/components/ChatPanel';
import { ErrorBanner } from '@/components/ErrorBanner';
import { LibraryPage } from '@/components/LibraryOverlay';
import { RuntimePanel, type BudgetSnapshot, type RuntimeLog } from '@/components/RuntimePanel';
import { Sidebar } from '@/components/Sidebar';
import { UploadModal } from '@/components/UploadModal';
import { VideoPanel } from '@/components/VideoPanel';
import { UploadIcon } from '@/components/icons';
import { api, eventSourceUrl } from '@/lib/api';
import { APIError, ErrorDetail } from '@/lib/errors';
import type {
  AgentAsset,
  AgentMessage,
  AgentRun,
  AgentThread,
  Collection,
  MediaItem,
  RunEvent,
  VideoSummary,
} from '@/lib/types';

type View = 'chat' | 'library';

const TERMINAL_VIDEO_STATUSES = new Set(['ready', 'failed', 'pending', 'uploading']);
const TERMINAL_RUN_EVENTS = new Set(['run_completed', 'run_failed', 'run_cancelled', 'run_interrupted']);

function mergeRunEvent(existing: RunEvent[] | undefined, event: RunEvent): RunEvent[] {
  const bySequence = new Map((existing ?? []).map(item => [item.sequence_number, item]));
  bySequence.set(event.sequence_number, event);
  return [...bySequence.values()].sort((a, b) => a.sequence_number - b.sequence_number);
}

// Streaming state for the one run the UI is subscribed to, pinned to its owning thread.
type LiveRun = { threadId: string; runId: string; text: string; reasoning: string };

// Below this width the 3-pane chat view folds the secondary media panel away so the
// sidebar + conversation keep usable room. Desktop (≥1180) is the untouched 3-pane layout.
const WIDE_BREAKPOINT = 1180;
function useWideViewport() {
  const [wide, setWide] = useState(() => typeof window === 'undefined' || window.innerWidth >= WIDE_BREAKPOINT);
  useEffect(() => {
    const onResize = () => setWide(window.innerWidth >= WIDE_BREAKPOINT);
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, []);
  return wide;
}

export default function App() {
  const [view, setView] = useState<View>(() => {
    const stored = sessionStorage.getItem('ovs-view');
    return (stored === 'library' ? 'library' : 'chat') as View;
  });
  const [videos, setVideos] = useState<MediaItem[]>([]);
  const [threads, setThreads] = useState<AgentThread[]>([]);
  const [activeThreadId, setActiveThreadId] = useState<string | null>(null);
  const [messages, setMessages] = useState<AgentMessage[]>([]);
  const [assets, setAssets] = useState<AgentAsset[]>([]);
  const [draft, setDraft] = useState('');
  const [attachedAssetIds, setAttachedAssetIds] = useState<string[]>([]);
  // The single run currently streaming, pinned to the thread that owns it. All live-stream
  // state lives in this one object so a run can never render inside another conversation,
  // and a busy thread can re-attach to its run after a page refresh.
  const [liveRun, setLiveRun] = useState<LiveRun | null>(null);
  // True from send-click until the run is accepted — bridges the POST round-trip so the
  // user bubble + working indicator appear instantly instead of after the server replies.
  const [sendPending, setSendPending] = useState(false);
  const [budgetSnapshot, setBudgetSnapshot] = useState<BudgetSnapshot | null>(null);
  const [runtimeLog, setRuntimeLog] = useState<RuntimeLog[]>([]);
  const [runEventsByRunId, setRunEventsByRunId] = useState<Record<string, RunEvent[]>>({});
  const [collections, setCollections] = useState<Collection[]>([]);
  const [activeVideoId, setActiveVideoId] = useState<string | null>(null);
  const [briefings, setBriefings] = useState<Record<string, VideoSummary>>({});
  const [seekRequest, setSeekRequest] = useState<{ sec: number; nonce: number } | null>(null);
  const [debugMode, setDebugMode] = useState(false);

  // Reset the right panel to the Media tab when switching conversations.
  useEffect(() => {
    setDebugMode(false);
  }, [activeThreadId]);
  const [error, setError] = useState<ErrorDetail | null>(null);
  const [uploadOpen, setUploadOpen] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const eventSourceRef = useRef<EventSource | null>(null);
  const sendingRef = useRef(false); // sync guard: blocks a 2nd run before liveRun is set
  const briefingRequestedRef = useRef<Set<string>>(new Set());
  // Mirror for SSE handlers — they fire long after the closure captured activeThreadId.
  const activeThreadIdRef = useRef<string | null>(null);
  useEffect(() => { activeThreadIdRef.current = activeThreadId; }, [activeThreadId]);
  // Run IDs already re-attached once this page load — prevents a resubscribe loop when a
  // stream errors while its run is still marked running.
  const resumeAttemptedRef = useRef<Set<string>>(new Set());
  const wide = useWideViewport();

  const activeThread = useMemo(
    () => threads.find(thread => thread.id === activeThreadId) ?? null,
    [activeThreadId, threads],
  );

  // liveRun projected onto the open conversation — null while the streaming run belongs
  // to a different thread, so its bubble can only ever render in its own conversation.
  const activeLive = liveRun && liveRun.threadId === activeThreadId ? liveRun : null;

  // Videos explicitly in scope for this thread — used by the VideoPanel and RuntimePanel.
  // In library mode we expose all videos but limit the VideoPanel dropdown separately below.
  const scopedVideos = useMemo(() => {
    if (!activeThread) return [];
    if (activeThread.corpus_mode === 'library') return videos;
    const collectionIds = activeThread.corpus_collection_ids ?? [];
    if (collectionIds.length > 0) {
      // Build union of video IDs from all selected collections using frontend-cached media_ids.
      const inScope = new Set<string>();
      for (const colId of collectionIds) {
        const col = collections.find(c => c.id === colId);
        for (const mid of col?.media_ids ?? []) inScope.add(mid);
      }
      // Also include any individually-selected media IDs.
      for (const mid of activeThread.corpus_media_ids ?? []) inScope.add(mid);
      return videos.filter(v => inScope.has(v.id));
    }
    const ids = new Set(activeThread.corpus_media_ids ?? []);
    return ids.size > 0 ? videos.filter(v => ids.has(v.id)) : [];
  }, [activeThread, videos, collections]);

  // Videos shown in VideoPanel's dropdown.
  // Library mode: full video list so the user can browse and pick any media (metadata only — heavy
  // data is fetched on demand when a video is actually selected).
  // Scoped modes: only the videos in the thread's corpus.
  const panelVideos = useMemo(() => {
    if (!activeThread) return [];
    if (activeThread.corpus_mode === 'library') return videos;
    return scopedVideos;
  }, [activeThread, videos, scopedVideos]);

  const setUnknownError = useCallback((err: unknown, fallback = 'Request failed') => {
    if (err instanceof APIError) {
      setError(err.detail);
      return;
    }
    setError({
      error: fallback,
      error_type: 'UnknownError',
      details: err instanceof Error ? err.message : 'Unexpected error',
    });
  }, []);

  const loadVideos = useCallback(async () => {
    const next = await api.listMedia();
    setVideos(next);
  }, []);

  const loadCollections = useCallback(async () => {
    const next = await api.listCollections();
    setCollections(next);
  }, []);

  const loadThreads = useCallback(async () => {
    const next = await api.listThreads();
    setThreads(next);
    setActiveThreadId(current => current ?? next[0]?.id ?? null);
  }, []);

  const loadThreadDetails = useCallback(async (threadId: string) => {
    const [nextMessages, nextAssets] = await Promise.all([
      api.listThreadMessages(threadId),
      api.listThreadAssets(threadId),
    ]);
    setMessages(nextMessages);
    setAssets(nextAssets);
  }, []);

  useEffect(() => {
    Promise.all([loadVideos(), loadThreads(), loadCollections()])
      .then(() => setError(null))
      .catch(setUnknownError);
  }, [loadThreads, loadVideos, loadCollections, setUnknownError]);

  useEffect(() => {
    if (!activeThreadId) {
      setMessages([]);
      setAssets([]);
      setBudgetSnapshot(null);
      setRuntimeLog([]);
      setRunEventsByRunId({});
      return;
    }
    loadThreadDetails(activeThreadId).catch(setUnknownError);
  }, [activeThreadId, loadThreadDetails, setUnknownError]);

  useEffect(() => {
    const runIds = [...new Set(messages.map(message => message.run_id).filter(Boolean))];
    const missingRunIds = runIds.filter(runId => !runEventsByRunId[runId]);
    if (missingRunIds.length === 0) return;

    Promise.all(
      missingRunIds.map(async runId => [runId, await api.listRunEvents(runId)] as const),
    )
      .then(entries => {
        setRunEventsByRunId(prev => {
          const next = { ...prev };
          for (const [runId, events] of entries) {
            next[runId] = events;
          }
          return next;
        });
      })
      .catch(setUnknownError);
  }, [messages, runEventsByRunId, setUnknownError]);

  // Rehydrate the context-budget snapshot when revisiting a finished thread, so the
  // token-usage donut shows the last run's breakdown instead of disappearing. A live
  // run owns the snapshot, so skip while streaming.
  useEffect(() => {
    if (activeLive) return;
    const runIds = [...new Set(messages.map(m => m.run_id).filter(Boolean))] as string[];
    for (let i = runIds.length - 1; i >= 0; i--) {
      const evs = runEventsByRunId[runIds[i]];
      if (!evs) continue;
      const started = [...evs].reverse().find(e => e.event_type === 'model_call_started');
      if (started) {
        const completed = [...evs].reverse().find(e => e.event_type === 'model_call_completed');
        setBudgetSnapshot({
          ...(started.payload as BudgetSnapshot),
          actual_input_tokens: completed?.payload.last_call_input_tokens as number | undefined,
        });
        return;
      }
    }
  }, [messages, runEventsByRunId, activeLive]);

  // Reset active video on thread switch so conversation A never inherits conversation B's player state
  useEffect(() => {
    setActiveVideoId(null);
  }, [activeThreadId]);

  // Clear activeVideoId if the selected video is no longer in scope
  useEffect(() => {
    setActiveVideoId(current => {
      if (!current) return null;
      return scopedVideos.some(v => v.id === current) ? current : null;
    });
  }, [scopedVideos]);

  // Auto-select when exactly one video is in scope and nothing is selected.
  // Depends on activeVideoId so it re-evaluates on the render after the thread-switch
  // reset clears the selection — avoiding a race where the selection was still non-null
  // when the panel's scope had already changed to a different video.
  useEffect(() => {
    if (!activeVideoId && panelVideos.length === 1) {
      setActiveVideoId(panelVideos[0].id);
    }
  }, [activeVideoId, panelVideos]);

  // Load briefing for active video on demand; retry when status transitions to ready
  const activeVideoStatus = videos.find(v => v.id === activeVideoId)?.status;
  useEffect(() => {
    if (!activeVideoId || briefings[activeVideoId]) return;
    if (briefingRequestedRef.current.has(activeVideoId)) return;
    briefingRequestedRef.current.add(activeVideoId);
    api.getBriefing(activeVideoId)
      .then(briefing => setBriefings(prev => ({ ...prev, [activeVideoId]: briefing })))
      .catch(err => {
        briefingRequestedRef.current.delete(activeVideoId);
        console.error(err);
      });
  }, [activeVideoId, activeVideoStatus]); // eslint-disable-line react-hooks/exhaustive-deps

  const hasProcessing = videos.some(video => !TERMINAL_VIDEO_STATUSES.has(video.status));
  useEffect(() => {
    if (!hasProcessing) return;
    const id = setInterval(() => {
      api.listMedia().then(setVideos).catch(console.error);
    }, 3000);
    return () => clearInterval(id);
  }, [hasProcessing]);

  useEffect(() => { sessionStorage.setItem('ovs-view', view); }, [view]);

  useEffect(() => () => eventSourceRef.current?.close(), []);

  const createThread = useCallback(async (videoIds: string[] = []) => {
    const thread = await api.createThread({
      title: videoIds.length === 1
        ? videos.find(video => video.id === videoIds[0])?.title ?? 'Video conversation'
        : 'New conversation',
      corpus_mode: videoIds.length > 0 ? 'selected_media' : 'library',
      corpus_media_ids: videoIds,
    });
    setThreads(prev => [thread, ...prev]);
    setActiveThreadId(thread.id);
    setMessages([]);
    setAssets([]);
    setAttachedAssetIds([]);
    setBudgetSnapshot(null);
    setRuntimeLog([]);
    setRunEventsByRunId({});
    setView('chat');
    return thread;
  }, [videos]);

  const ensureThread = useCallback(async () => {
    if (activeThread) return activeThread;
    return createThread();
  }, [activeThread, createThread]);

  const updateTitle = useCallback(async (threadId: string, title: string) => {
    await api.updateThread(threadId, { title });
    setThreads(prev => prev.map(t => t.id === threadId ? { ...t, title } : t));
  }, []);

  const deleteThread = useCallback(async (threadId: string) => {
    await api.deleteThread(threadId);
    setThreads(prev => {
      const next = prev.filter(t => t.id !== threadId);
      setActiveThreadId(current => {
        if (current !== threadId) return current;
        return next[0]?.id ?? null;
      });
      return next;
    });
  }, []);

  const subscribeToRun = useCallback((run: AgentRun) => {
    eventSourceRef.current?.close();
    setLiveRun({ threadId: run.thread_id, runId: run.id, text: '', reasoning: '' });
    const source = new EventSource(eventSourceUrl(`/api/runs/${run.id}/events`), {
      withCredentials: true,
    });
    eventSourceRef.current = source;
    setRuntimeLog([]);
    setBudgetSnapshot(null);
    setRunEventsByRunId(prev => ({ ...prev, [run.id]: prev[run.id] ?? [] }));

    const parseEvent = (event: Event) => JSON.parse((event as MessageEvent).data) as RunEvent;
    const appendRuntimeEvent = (runEvent: RunEvent) => {
      setRunEventsByRunId(prev => ({
        ...prev,
        [runEvent.run_id]: mergeRunEvent(prev[runEvent.run_id], runEvent),
      }));
      setRuntimeLog(prev => [
        {
          id: `${runEvent.sequence_number}-${runEvent.event_type}`,
          event_type: runEvent.event_type,
          payload: runEvent.payload,
        },
        ...prev,
      ].slice(0, 12));
    };
    const captureRuntimeEvent = (event: Event) => {
      const runEvent = parseEvent(event);
      appendRuntimeEvent(runEvent);
      // The budget donut belongs to the conversation being viewed — don't let a run
      // streaming in another thread overwrite it.
      if (activeThreadIdRef.current !== run.thread_id) return;
      if (runEvent.event_type === 'model_call_started') {
        setBudgetSnapshot(runEvent.payload as BudgetSnapshot);
      }
      if (runEvent.event_type === 'model_call_completed') {
        setBudgetSnapshot(prev => prev ? {
          ...prev,
          actual_input_tokens: runEvent.payload.last_call_input_tokens as number | undefined,
        } : prev);
      }
    };
    [
      'run_started',
      'model_call_started',
      'model_call_completed',
      'compaction_checked',
      'compaction_inflight',
      'agent_call_started',
      'agent_call_completed',
      'message_created',
      'tool_call_completed',
    ].forEach(eventType => source.addEventListener(eventType, captureRuntimeEvent));

    source.addEventListener('text_delta', event => {
      const runEvent = parseEvent(event);
      const text = String(runEvent.payload.text ?? '');
      setLiveRun(prev => (prev && prev.runId === run.id ? { ...prev, text: prev.text + text } : prev));
    });

    // Reasoning (thinking) deltas — Redis-only like text_delta, never persisted. Feeds the
    // collapsible thinking panel; the durable trace is reloaded with the thread on finish.
    source.addEventListener('reasoning_delta', event => {
      const runEvent = parseEvent(event);
      const text = String(runEvent.payload.text ?? '');
      setLiveRun(prev => (prev && prev.runId === run.id ? { ...prev, reasoning: prev.reasoning + text } : prev));
    });

    // Tear down the stream and reconcile with the server. Refresh the thread list always
    // (status/title/tokens changed), but reload messages only when the finished run's
    // thread is the one on screen — never clobber another conversation's view.
    const teardown = () => {
      source.close();
      setLiveRun(prev => (prev && prev.runId === run.id ? null : prev));
      api.listThreads().then(setThreads).catch(setUnknownError);
      if (activeThreadIdRef.current === run.thread_id) {
        loadThreadDetails(run.thread_id).catch(setUnknownError);
      }
    };
    const finish = (event: Event) => {
      const runEvent = parseEvent(event);
      if (!TERMINAL_RUN_EVENTS.has(runEvent.event_type)) return;
      appendRuntimeEvent(runEvent);
      teardown();
    };
    source.addEventListener('run_completed', finish);
    source.addEventListener('run_failed', finish);
    source.addEventListener('run_cancelled', finish);
    source.addEventListener('run_interrupted', finish);
    source.onerror = teardown;
  }, [loadThreadDetails, setUnknownError]);

  // Re-attach to a run that is still executing server-side — the page was refreshed (or the
  // stream dropped) while the open conversation is busy. Past step events reload via the
  // run-events effect; the resumed SSE stream carries everything from here on. One attempt
  // per run per page load, so a broken stream can't loop resubscribes.
  useEffect(() => {
    if (!activeThread || liveRun) return;
    if (activeThread.status !== 'busy' || !activeThread.active_run_id) return;
    const runId = activeThread.active_run_id;
    if (resumeAttemptedRef.current.has(runId)) return;
    resumeAttemptedRef.current.add(runId);
    api.getRun(runId)
      .then(run => {
        if (run.status === 'running' && activeThreadIdRef.current === run.thread_id) {
          subscribeToRun(run);
        }
      })
      .catch(console.error);
  }, [activeThread, liveRun, subscribeToRun]);

  // Ask the server to stop the streaming run; it winds down as `cancelled` and the
  // run_cancelled event tears the stream down through the normal finish path.
  const cancelActiveRun = useCallback(() => {
    if (!liveRun) return;
    api.cancelRun(liveRun.runId).catch(setUnknownError);
  }, [liveRun, setUnknownError]);

  const sendMessage = useCallback(async () => {
    const content = draft.trim();
    if (!content || liveRun || sendingRef.current) return;
    sendingRef.current = true;
    setSendPending(true);
    try {
      const thread = await ensureThread();
      const assetIds = [...attachedAssetIds];
      setDraft('');
      setAttachedAssetIds([]);
      setMessages(prev => [
        ...prev,
        {
          id: `local-${Date.now()}`,
          thread_id: thread.id,
          run_id: '',
          sequence_number: prev.length + 1,
          role: 'user',
          content,
          content_parts: [],
          asset_ids: assetIds,
          tool_name: null,
          tool_call_id: null,
          child_run_id: null,
          token_count_estimate: null,
          metadata: {},
          user_id: null,
          created_at: new Date().toISOString(),
        },
      ]);
      const run = await api.startThreadRun(thread.id, content, assetIds);
      subscribeToRun(run);
    } catch (err) {
      setUnknownError(err);
    } finally {
      sendingRef.current = false;
      setSendPending(false);
    }
  }, [attachedAssetIds, draft, ensureThread, setUnknownError, liveRun, subscribeToRun]);

  const attachImage = useCallback(async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    try {
      const thread = await ensureThread();
      const dataUrl = await readFileAsDataUrl(file);
      const [, dataBase64 = dataUrl] = dataUrl.split(',');
      const asset = await api.createThreadAsset(thread.id, {
        kind: 'user_image',
        title: file.name,
        content_parts: [{
          type: 'image',
          media_type: file.type || 'image/png',
          data_base64: dataBase64,
          name: file.name,
        }],
        metadata: { source: 'user_upload', size_bytes: file.size },
      });
      setAssets(prev => [asset, ...prev]);
      setAttachedAssetIds(prev => [...prev, asset.id]);
    } catch (err) {
      setUnknownError(err, 'Image attach failed');
    }
  }, [ensureThread, setUnknownError]);

  const onSeekVideo = useCallback((videoId: string, sec: number) => {
    setActiveVideoId(videoId);
    setSeekRequest({ sec, nonce: Date.now() });
  }, []);

  const onVideoUploaded = useCallback(() => {
    api.listMedia().then(setVideos).catch(console.error);
  }, []);

  const onVideoDeleted = useCallback((videoId: string) => {
    setVideos(prev => prev.filter(video => video.id !== videoId));
  }, []);

  const toggleAsset = useCallback((assetId: string) => {
    setAttachedAssetIds(prev =>
      prev.includes(assetId) ? prev.filter(id => id !== assetId) : [...prev, assetId],
    );
  }, []);

  const updateScope = useCallback(async (
    mediaIds: string[],
    collectionIds: string[],
  ) => {
    if (!activeThreadId) return;
    const mode = mediaIds.length === 0 && collectionIds.length === 0 ? 'library' : 'selected_media';
    const updated = await api.updateThread(activeThreadId, {
      corpus_mode: mode,
      corpus_media_ids: mediaIds,
      corpus_collection_id: null,
      corpus_collection_ids: collectionIds,
    });
    setThreads(prev => prev.map(t => t.id === activeThreadId ? updated : t));
  }, [activeThreadId]);

  const sidebarPanel = (
    <Sidebar
      threads={threads}
      activeThreadId={activeThreadId}
      onSelectThread={setActiveThreadId}
      onNewThread={() => createThread().catch(setUnknownError)}
      onUpdateTitle={(id, title) => updateTitle(id, title).catch(setUnknownError)}
      onDeleteThread={id => deleteThread(id).catch(setUnknownError)}
    />
  );
  const chatPanelEl = (
    <ChatPanel
      thread={activeThread}
      messages={messages}
      streamingText={activeLive?.text ?? ''}
      streamingReasoning={activeLive?.reasoning ?? ''}
      streamingRunId={activeLive?.runId ?? null}
      sendPending={sendPending}
      sendLocked={Boolean(liveRun) || sendPending}
      onCancelRun={liveRun ? cancelActiveRun : undefined}
      runtimeLog={runtimeLog}
      runEventsByRunId={runEventsByRunId}
      draft={draft}
      setDraft={setDraft}
      onSend={() => { void sendMessage(); }}
      attachedAssetIds={attachedAssetIds}
      onToggleAsset={toggleAsset}
      assets={assets}
      fileInputRef={fileInputRef}
      videos={videos}
      collections={collections}
      onUpdateScope={(mediaIds, collectionIds) => { void updateScope(mediaIds, collectionIds); }}
      onSeekVideo={onSeekVideo}
      budgetSnapshot={budgetSnapshot}
      onOpenUpload={() => setUploadOpen(true)}
      onNewThread={() => createThread().catch(setUnknownError)}
    />
  );

  return (
    <>
      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        style={{ display: 'none' }}
        onChange={attachImage}
      />
      <header className="topbar">
        <div style={{ flex: 1 }}>
          <Brand />
        </div>
        <div className="view-switcher">
          {(['chat', 'library'] as View[]).map(nextView => (
            <button
              key={nextView}
              type="button"
              onClick={() => setView(nextView)}
              className={view === nextView ? 'active' : ''}
            >
              {nextView === 'chat' ? 'Conversations' : 'Library'}
            </button>
          ))}
        </div>
        <div style={{ flex: 1, display: 'flex', justifyContent: 'flex-end' }}>
          <button className="upload-button" type="button" onClick={() => setUploadOpen(true)}>
            <UploadIcon />
            Upload Media
          </button>
        </div>
      </header>

      {error && (
        <div style={{ padding: '16px 24px', background: 'var(--bg)' }}>
          <ErrorBanner error={error} />
        </div>
      )}

      {view === 'chat' ? (
        wide ? (
          <Group key="chat-3" orientation="horizontal" style={{ flex: 1, minHeight: 0 }}>
            <Panel defaultSize="20%" minSize="13%" maxSize="30%">{sidebarPanel}</Panel>
            <Separator className="resize-handle" />
            <Panel defaultSize="50%" minSize="28%" maxSize="56%">{chatPanelEl}</Panel>
            <Separator className="resize-handle" />
            <Panel defaultSize="30%" minSize="18%" maxSize="45%">
              <RightPanel
                debugMode={debugMode}
                setDebugMode={setDebugMode}
                convVideos={panelVideos}
                scopedVideos={scopedVideos}
                activeVideoId={activeVideoId}
                onSwitchVideo={setActiveVideoId}
                briefings={briefings}
                onOpenLibrary={() => setView('library')}
                seekRequest={seekRequest}
                thread={activeThread}
                assets={assets}
                attachedAssetIds={attachedAssetIds}
                budgetSnapshot={budgetSnapshot}
                runtimeLog={runtimeLog}
                onToggleAsset={toggleAsset}
              />
            </Panel>
          </Group>
        ) : (
          // Narrow: a plain flex row (no resizable panels) — the media panel is dropped so
          // the sidebar + conversation keep room. Fixed sidebar, flexible chat.
          <div style={{ display: 'flex', flex: 1, minHeight: 0 }}>
            <div style={{ width: 240, flexShrink: 0, minWidth: 0, borderRight: '1px solid var(--border)' }}>{sidebarPanel}</div>
            <div style={{ flex: 1, minWidth: 0 }}>{chatPanelEl}</div>
          </div>
        )
      ) : (
        <LibraryPage
          videos={videos}
          collections={collections}
          onUpload={() => setUploadOpen(true)}
          onVideoDeleted={onVideoDeleted}
          onOpenInChat={videoId => createThread([videoId]).then(() => undefined)}
          onVideoRenamed={(videoId, title) => {
            setVideos(prev => prev.map(video => video.id === videoId ? { ...video, title } : video));
          }}
          onCollectionsChanged={() => { void loadCollections(); }}
        />
      )}

      <UploadModal
        open={uploadOpen}
        onClose={() => setUploadOpen(false)}
        onUploaded={onVideoUploaded}
      />
    </>
  );
}

const DEBUG_UI = import.meta.env.DEV;

function RightPanel({
  debugMode,
  setDebugMode,
  convVideos,
  scopedVideos,
  activeVideoId,
  onSwitchVideo,
  briefings,
  onOpenLibrary,
  seekRequest,
  thread,
  assets,
  attachedAssetIds,
  budgetSnapshot,
  runtimeLog,
  onToggleAsset,
}: {
  debugMode: boolean;
  setDebugMode: (v: boolean) => void;
  convVideos: MediaItem[];
  scopedVideos: MediaItem[];
  activeVideoId: string | null;
  onSwitchVideo: (id: string) => void;
  briefings: Record<string, VideoSummary>;
  onOpenLibrary: () => void;
  seekRequest: { sec: number; nonce: number } | null;
  thread: AgentThread | null;
  assets: AgentAsset[];
  attachedAssetIds: string[];
  budgetSnapshot: BudgetSnapshot | null;
  runtimeLog: RuntimeLog[];
  onToggleAsset: (assetId: string) => void;
}) {
  return (
    <div style={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
      {DEBUG_UI && (
        <div className="right-panel-tabs">
          <button type="button" className={!debugMode ? 'active' : ''} onClick={() => setDebugMode(false)}>
            Media
          </button>
          <button type="button" className={debugMode ? 'active' : ''} onClick={() => setDebugMode(true)}>
            Debug
          </button>
        </div>
      )}
      <div style={{ flex: 1, minHeight: 0, overflow: debugMode ? 'auto' : 'hidden' }}>
        {DEBUG_UI && debugMode ? (
          <RuntimePanel
            thread={thread}
            scopedVideos={scopedVideos}
            assets={assets}
            attachedAssetIds={attachedAssetIds}
            budgetSnapshot={budgetSnapshot}
            runtimeLog={runtimeLog}
            onToggleAsset={onToggleAsset}
          />
        ) : (
          <VideoPanel
            convVideos={convVideos}
            activeVideoId={activeVideoId}
            onSwitchVideo={onSwitchVideo}
            briefings={briefings}
            onOpenLibrary={onOpenLibrary}
            seekRequest={seekRequest}
          />
        )}
      </div>
    </div>
  );
}

function Brand() {
  return (
    <img src="/full_logo_OVS_without_background.png" alt="OpenVideoSearch" style={{ height: 32, width: 'auto' }} />
  );
}

function readFileAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}
