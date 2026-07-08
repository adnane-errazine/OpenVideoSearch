import { useEffect, useMemo, useRef, useState } from 'react';
import type { AgentAsset, AgentMessage, AgentThread, Collection, MediaItem, RunEvent } from '@/lib/types';
import type { BudgetSnapshot, RuntimeLog } from './RuntimePanel';
import { SECTION_META, TIER_COLOR } from './RuntimePanel';
import { fmtTokens, fmtSec } from '@/lib/format';
import { api } from '@/lib/api';
import { ChevronDownIcon, CloseIcon, FilmIcon, SendIcon, SpinnerIcon, StopIcon, UploadIcon } from './icons';
import { MarkdownRenderer } from './MarkdownRenderer';

interface Props {
  thread: AgentThread | null;
  messages: AgentMessage[];
  streamingText: string;
  streamingReasoning: string;
  streamingRunId: string | null;
  sendPending: boolean;
  // True while ANY run is streaming (even in another conversation) — the client supports
  // one live stream at a time, so the composer locks everywhere until it finishes.
  sendLocked: boolean;
  // Present while a run can be stopped; turns the locked send button into a Stop button.
  onCancelRun?: () => void;
  runtimeLog: RuntimeLog[];
  runEventsByRunId: Record<string, RunEvent[]>;
  draft: string;
  setDraft: (v: string) => void;
  onSend: () => void;
  attachedAssetIds: string[];
  onToggleAsset: (id: string) => void;
  assets: AgentAsset[];
  fileInputRef: React.RefObject<HTMLInputElement | null>;
  videos: MediaItem[];
  collections: Collection[];
  onUpdateScope: (mediaIds: string[], collectionIds: string[]) => void;
  onSeekVideo: (videoId: string, sec: number) => void;
  budgetSnapshot?: BudgetSnapshot | null;
  onOpenUpload: () => void;
  onNewThread: () => void;
}

type Turn = {
  runId: string;
  userMessage: AgentMessage | null;
  assistantMessage: AgentMessage | null;
};

function groupIntoTurns(messages: AgentMessage[]): Turn[] {
  const byRunId = new Map<string, Turn>();
  const runOrder: string[] = [];
  for (const msg of messages) {
    if (!msg.run_id) continue;
    let turn = byRunId.get(msg.run_id);
    if (!turn) {
      turn = { runId: msg.run_id, userMessage: null, assistantMessage: null };
      byRunId.set(msg.run_id, turn);
      runOrder.push(msg.run_id);
    }
    if (msg.role === 'user') turn.userMessage = msg;
    else if (msg.role === 'assistant') turn.assistantMessage = msg;
  }
  // Only render orchestrator turns — searcher runs produce only tool_result/agent_call
  // messages (no user or assistant) and should not appear as top-level chat bubbles.
  return runOrder
    .map(id => byRunId.get(id))
    .filter((t): t is Turn => t !== undefined && (t.userMessage !== null || t.assistantMessage !== null));
}

export function ChatPanel({
  thread,
  messages,
  streamingText,
  streamingReasoning,
  streamingRunId,
  sendPending,
  sendLocked,
  onCancelRun,
  runtimeLog,
  runEventsByRunId,
  draft,
  setDraft,
  onSend,
  attachedAssetIds,
  onToggleAsset,
  assets,
  fileInputRef,
  videos,
  collections,
  onUpdateScope,
  onSeekVideo,
  budgetSnapshot,
  onOpenUpload,
  onNewThread,
}: Props) {
  const bottomRef = useRef<HTMLDivElement>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  const [scopeOpen, setScopeOpen] = useState(false);
  const [scopeQuery, setScopeQuery] = useState('');
  const scopeRef = useRef<HTMLDivElement>(null);
  const [ctxOpen, setCtxOpen] = useState(false);
  const ctxRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages.length, streamingText, streamingReasoning, runtimeLog.length]);

  useEffect(() => {
    if (!scopeOpen) { setScopeQuery(''); return; }
    const handler = (e: MouseEvent) => {
      if (scopeRef.current && !scopeRef.current.contains(e.target as Node)) {
        setScopeOpen(false);
      }
    };
    document.addEventListener('mousedown', handler);
    return () => document.removeEventListener('mousedown', handler);
  }, [scopeOpen]);

  useEffect(() => {
    if (!ctxOpen) return;
    const handler = (e: MouseEvent) => {
      if (ctxRef.current && !ctxRef.current.contains(e.target as Node)) {
        setCtxOpen(false);
      }
    };
    document.addEventListener('mousedown', handler);
    return () => document.removeEventListener('mousedown', handler);
  }, [ctxOpen]);

  const turns = useMemo(() => groupIntoTurns(messages), [messages]);
  const localUserMsg = useMemo(() => messages.find(m => !m.run_id) ?? null, [messages]);

  // Per-tool token contributions of the last orchestrator turn, to itemize the donut's
  // "Tool results & tail" bucket. Tool results carry the inline asset content the model
  // actually read; grouping by tool name shows which retrieval dominated the context.
  const runToolItems = useMemo(() => {
    const lastRunId = turns[turns.length - 1]?.runId;
    if (!lastRunId) return [] as { label: string; tokens: number }[];
    const byLabel = new Map<string, number>();
    for (const m of messages) {
      if (m.run_id !== lastRunId) continue;
      if (m.role !== 'tool_result' && m.role !== 'agent_result') continue;
      const label = m.role === 'agent_result' ? 'searcher handoff' : (m.tool_name ?? 'tool');
      byLabel.set(label, (byLabel.get(label) ?? 0) + (m.token_count_estimate ?? 0));
    }
    return [...byLabel.entries()]
      .map(([label, tokens]) => ({ label, tokens }))
      .filter(t => t.tokens > 0)
      .sort((a, b) => b.tokens - a.tokens);
  }, [messages, turns]);

  // Resolve 8-char media_id prefix (from seek:// links) back to the full nanoid.
  const resolvedOnSeekVideo = useMemo(() => {
    if (!onSeekVideo) return undefined;
    return (shortOrFullId: string, sec: number) => {
      const video = videos.find(v => v.id === shortOrFullId || v.id.startsWith(shortOrFullId));
      if (video) onSeekVideo(video.id, sec);
    };
  }, [onSeekVideo, videos]);
  const isStreaming = Boolean(streamingRunId) || sendPending;
  const hasContent = turns.length > 0 || isStreaming;

  const isLibrary = !thread || thread.corpus_mode === 'library';
  // Individual media selections — stored separately from collection IDs on the backend.
  const selectedIds = new Set(thread?.corpus_media_ids ?? []);

  // Local collection selection state — synced from thread.corpus_collection_ids on thread switch.
  // Backward compat: legacy single-collection threads (corpus_collection_id) are also handled.
  const [selectedCollectionIds, setSelectedCollectionIds] = useState<Set<string>>(() => {
    if ((thread?.corpus_collection_ids ?? []).length > 0) return new Set(thread!.corpus_collection_ids);
    if (thread?.corpus_mode === 'collection' && thread.corpus_collection_id) return new Set([thread.corpus_collection_id]);
    return new Set();
  });

  useEffect(() => {
    if ((thread?.corpus_collection_ids ?? []).length > 0) {
      setSelectedCollectionIds(new Set(thread!.corpus_collection_ids));
    } else if (thread?.corpus_mode === 'collection' && thread.corpus_collection_id) {
      setSelectedCollectionIds(new Set([thread.corpus_collection_id]));
    } else {
      setSelectedCollectionIds(new Set());
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [thread?.id]);

  const toggleCollection = (collectionId: string) => {
    const next = new Set(selectedCollectionIds);
    if (next.has(collectionId)) next.delete(collectionId);
    else next.add(collectionId);
    setSelectedCollectionIds(next);
    onUpdateScope([...selectedIds], [...next]);
  };

  const toggleVideo = (videoId: string) => {
    const next = new Set(selectedIds);
    if (next.has(videoId)) next.delete(videoId);
    else next.add(videoId);
    onUpdateScope([...next], [...selectedCollectionIds]);
  };

  const numCollections = selectedCollectionIds.size;
  const numMedia = selectedIds.size;
  const scopeLabel = !thread
    ? ''
    : numCollections === 0 && numMedia === 0
      ? 'All media'
      : numCollections === 1 && numMedia === 0
        ? (collections.find(c => c.id === [...selectedCollectionIds][0])?.name ?? 'Collection')
        : numCollections > 1 && numMedia === 0
          ? `${numCollections} collections`
          : numCollections === 0
            ? `${numMedia} item${numMedia === 1 ? '' : 's'}`
            : `${numCollections} col. + ${numMedia} item${numMedia === 1 ? '' : 's'}`;

  // Empty-state suggestion chips, seeded from the newest ready media in scope.
  const suggestions = useMemo(() => {
    const scopeIds = new Set(thread?.corpus_media_ids ?? []);
    const pool = (scopeIds.size > 0 ? videos.filter(v => scopeIds.has(v.id)) : videos)
      .filter(v => v.status === 'ready')
      .sort((a, b) => b.created_at.localeCompare(a.created_at));
    const newest = pool[0];
    if (!newest) return [];
    const name = newest.title.length > 40 ? newest.title.slice(0, 40) + '…' : newest.title;
    if (newest.kind === 'image') {
      return [`Summarize "${name}"`, `Describe everything visible in "${name}"`];
    }
    return [
      `Summarize "${name}"`,
      `List the key moments in "${name}" with timestamps`,
      `Build a chapter-by-chapter outline of "${name}"`,
    ];
  }, [thread, videos]);

  // Scope picker filtering — keep the dropdown usable with hundreds/thousands of items.
  const SCOPE_RENDER_CAP = 50;
  const sq = scopeQuery.trim().toLowerCase();
  const filteredCollections = sq ? collections.filter(c => c.name.toLowerCase().includes(sq)) : collections;
  const matchedVideos = sq ? videos.filter(v => v.title.toLowerCase().includes(sq)) : videos;
  const shownVideos = matchedVideos.slice(0, SCOPE_RENDER_CAP);
  const selectedCount = selectedIds.size;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%', minWidth: 0, background: 'var(--bg)' }}>
      {/* Header */}
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12, padding: '10px 16px', borderBottom: '1px solid var(--border)', background: 'var(--panel)', flexShrink: 0, minHeight: 52 }}>
        <div style={{ minWidth: 0 }}>
          <div className="label">Conversation</div>
          <div style={{ display: 'flex', alignItems: 'baseline', gap: 8, marginTop: 1 }}>
            <div style={{ fontSize: 15, fontWeight: 700, color: 'var(--text)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
              {thread?.title || 'Select a conversation'}
            </div>
            {thread && ((thread.total_input_tokens ?? 0) + (thread.total_output_tokens ?? 0)) > 0 && (
              <span
                style={{ fontSize: 10, color: 'var(--dim)', whiteSpace: 'nowrap', flexShrink: 0 }}
                title={`Total API usage across all model calls — Input: ${thread.total_input_tokens ?? 0} · Output: ${thread.total_output_tokens ?? 0} tokens`}
              >
                {fmtTokens((thread.total_input_tokens ?? 0) + (thread.total_output_tokens ?? 0))}
              </span>
            )}
          </div>
        </div>
        {thread && (
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexShrink: 0 }}>
            {budgetSnapshot && (
              <ContextDonut
                snapshot={budgetSnapshot}
                open={ctxOpen}
                onToggle={() => setCtxOpen(o => !o)}
                containerRef={ctxRef}
                runToolItems={runToolItems}
              />
            )}
          <div ref={scopeRef} style={{ position: 'relative' }}>
            <button
              type="button"
              onClick={() => setScopeOpen(o => !o)}
              title="Choose which media the agent searches"
              style={{ display: 'flex', alignItems: 'center', gap: 6, background: 'var(--raised)', border: '1px solid var(--border2)', borderRadius: 999, padding: '5px 12px', fontSize: 11, fontWeight: 700, color: 'var(--accent2)', cursor: 'pointer' }}
            >
              <FilmIcon />
              <span style={{ color: 'var(--muted)', fontWeight: 600 }}>Searching</span>
              {scopeLabel}
              <ChevronDownIcon style={{ width: 9, height: 9, opacity: 0.7 }} />
            </button>
            {scopeOpen && (
              <div style={{ position: 'absolute', top: 'calc(100% + 6px)', right: 0, zIndex: 100, background: 'var(--panel)', border: '1px solid var(--border)', borderRadius: 10, boxShadow: '0 12px 36px rgba(24,24,27,0.15)', padding: 8, minWidth: 240, maxWidth: 320, maxHeight: 420, overflowY: 'auto' }}>
                {(videos.length > 8 || collections.length > 8) && (
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6, padding: '2px 4px 8px' }}>
                    <input
                      autoFocus
                      value={scopeQuery}
                      onChange={e => setScopeQuery(e.target.value)}
                      placeholder="Search media or collections…"
                      style={{ flex: 1, background: 'var(--raised)', border: '1px solid var(--border2)', borderRadius: 7, padding: '6px 9px', fontSize: 12, color: 'var(--text)' }}
                    />
                  </div>
                )}
                {(selectedCount > 0 || selectedCollectionIds.size > 0) && (
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '2px 8px 6px' }}>
                    <span style={{ fontSize: 10, color: 'var(--muted)' }}>
                      {selectedCollectionIds.size > 0
                        ? `${selectedCollectionIds.size} collection${selectedCollectionIds.size === 1 ? '' : 's'}`
                        : `${selectedCount} selected`}
                    </span>
                    <button type="button" onClick={() => { setSelectedCollectionIds(new Set()); onUpdateScope([], []); }} style={{ background: 'none', border: 'none', cursor: 'pointer', color: 'var(--accent)', fontSize: 10, fontWeight: 700 }}>Clear</button>
                  </div>
                )}
                <button
                  type="button"
                  onClick={() => { setSelectedCollectionIds(new Set()); onUpdateScope([], []); setScopeOpen(false); }}
                  style={{ width: '100%', display: 'flex', alignItems: 'center', gap: 8, padding: '6px 8px', borderRadius: 7, border: 'none', background: isLibrary ? 'rgba(22,163,74,0.08)' : 'transparent', cursor: 'pointer', fontSize: 12, fontWeight: 700, color: isLibrary ? 'var(--accent)' : 'var(--text)', textAlign: 'left' }}
                >
                  <span style={{ width: 14, height: 14, borderRadius: '50%', border: `2px solid ${isLibrary ? 'var(--accent)' : 'var(--border2)'}`, display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0 }}>
                    {isLibrary && <span style={{ width: 6, height: 6, borderRadius: '50%', background: 'var(--accent)' }} />}
                  </span>
                  All videos (Library)
                </button>
                {filteredCollections.length > 0 && (
                  <>
                    <div style={{ height: 1, background: 'var(--border)', margin: '6px 0' }} />
                    <div style={{ fontSize: 10, fontWeight: 700, color: 'var(--muted)', letterSpacing: '0.08em', textTransform: 'uppercase', padding: '2px 8px 4px' }}>Collections</div>
                    {filteredCollections.map(col => {
                      const checked = selectedCollectionIds.has(col.id);
                      return (
                        <button
                          key={col.id}
                          type="button"
                          onClick={() => { void toggleCollection(col.id); }}
                          style={{ width: '100%', display: 'flex', alignItems: 'center', gap: 8, padding: '6px 8px', borderRadius: 7, border: 'none', background: checked ? 'rgba(22,163,74,0.08)' : 'transparent', cursor: 'pointer', textAlign: 'left' }}
                        >
                          <span style={{ width: 14, height: 14, borderRadius: 3, border: `2px solid ${checked ? 'var(--accent)' : 'var(--border2)'}`, background: checked ? 'var(--accent)' : 'transparent', display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0 }}>
                            {checked && <span style={{ color: '#fff', fontSize: 9, fontWeight: 900, lineHeight: 1 }}>✓</span>}
                          </span>
                          <span style={{ fontSize: 12, fontWeight: 600, color: checked ? 'var(--accent)' : 'var(--text)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', flex: 1 }}>{col.name}</span>
                          <span style={{ fontSize: 10, color: 'var(--muted)', flexShrink: 0 }}>{col.media_count}</span>
                        </button>
                      );
                    })}
                  </>
                )}
                {matchedVideos.length > 0 && (
                  <>
                    <div style={{ height: 1, background: 'var(--border)', margin: '6px 0' }} />
                    <div style={{ fontSize: 10, fontWeight: 700, color: 'var(--muted)', letterSpacing: '0.08em', textTransform: 'uppercase', padding: '2px 8px 4px' }}>Select specific media</div>
                    {shownVideos.map(video => {
                      const checked = selectedIds.has(video.id);
                      return (
                        <button
                          key={video.id}
                          type="button"
                          onClick={() => toggleVideo(video.id)}
                          style={{ width: '100%', display: 'flex', alignItems: 'center', gap: 8, padding: '6px 8px', borderRadius: 7, border: 'none', background: checked ? 'rgba(22,163,74,0.06)' : 'transparent', cursor: 'pointer', textAlign: 'left' }}
                        >
                          <span style={{ width: 14, height: 14, borderRadius: 3, border: `2px solid ${checked ? 'var(--accent)' : 'var(--border2)'}`, background: checked ? 'var(--accent)' : 'transparent', display: 'flex', alignItems: 'center', justifyContent: 'center', flexShrink: 0 }}>
                            {checked && <span style={{ color: '#fff', fontSize: 9, fontWeight: 900, lineHeight: 1 }}>✓</span>}
                          </span>
                          <span style={{ fontSize: 12, fontWeight: 600, color: 'var(--text)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', flex: 1 }}>{video.title}</span>
                          <span style={{ fontSize: 10, color: 'var(--muted)', flexShrink: 0 }}>{video.status === 'ready' ? '' : video.status}</span>
                        </button>
                      );
                    })}
                    {matchedVideos.length > shownVideos.length && (
                      <div style={{ fontSize: 10, color: 'var(--muted)', padding: '4px 8px' }}>
                        +{matchedVideos.length - shownVideos.length} more — type to narrow
                      </div>
                    )}
                  </>
                )}
                {sq && filteredCollections.length === 0 && matchedVideos.length === 0 && (
                  <div style={{ fontSize: 12, color: 'var(--muted)', padding: '8px' }}>No matches.</div>
                )}
              </div>
            )}
          </div>
          </div>
        )}
      </div>

      {/* Messages */}
      <div style={{ flex: 1, minHeight: 0, overflowY: 'auto', padding: '16px 18px', display: 'flex', flexDirection: 'column', gap: 4 }}>
        {!hasContent ? (
          <div style={{ flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: 8, color: 'var(--muted)', padding: '0 32px' }}>
            <div style={{ width: 44, height: 44, borderRadius: 14, background: 'rgba(22,163,74,0.07)', border: '1px solid rgba(22,163,74,0.15)', display: 'flex', alignItems: 'center', justifyContent: 'center', marginBottom: 4 }}>
              <FilmIcon style={{ width: 18, height: 18, color: 'var(--accent)' }} />
            </div>
            {videos.length === 0 ? (
              <>
                <strong style={{ color: 'var(--text)', fontSize: 14 }}>Your library is empty</strong>
                <span style={{ fontSize: 12, textAlign: 'center', lineHeight: 1.55 }}>
                  Upload a video, audio file, or image to get started.
                </span>
                <button
                  type="button"
                  onClick={onOpenUpload}
                  style={{ marginTop: 8, background: 'var(--accent)', border: 'none', color: '#fff', borderRadius: 8, padding: '8px 14px', cursor: 'pointer', fontFamily: 'inherit', fontSize: 12, fontWeight: 700 }}
                >
                  Upload media
                </button>
              </>
            ) : (
              <>
                <strong style={{ color: 'var(--text)', fontSize: 14 }}>Ask anything about your media</strong>
                <span style={{ fontSize: 12, textAlign: 'center', lineHeight: 1.55 }}>
                  Questions, summaries, key moments, timestamps — the agent searches across your library to answer.
                </span>
                {!thread && (
                  <button
                    type="button"
                    onClick={onNewThread}
                    style={{ marginTop: 8, background: 'var(--accent)', border: 'none', color: '#fff', borderRadius: 8, padding: '8px 16px', cursor: 'pointer', fontFamily: 'inherit', fontSize: 12, fontWeight: 700 }}
                  >
                    New conversation
                  </button>
                )}
                {thread && suggestions.length > 0 && (
                  <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 6, marginTop: 10 }}>
                    {suggestions.map(s => (
                      <button
                        key={s}
                        type="button"
                        onClick={() => { setDraft(s); composerRef.current?.focus(); }}
                        style={{ background: 'var(--panel)', border: '1px solid var(--border)', borderRadius: 999, padding: '7px 14px', fontSize: 12, color: 'var(--text)', cursor: 'pointer', fontFamily: 'inherit', maxWidth: '100%', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}
                        onMouseEnter={e => { e.currentTarget.style.background = 'var(--raised)'; e.currentTarget.style.borderColor = 'var(--border2)'; }}
                        onMouseLeave={e => { e.currentTarget.style.background = 'var(--panel)'; e.currentTarget.style.borderColor = 'var(--border)'; }}
                      >
                        {s}
                      </button>
                    ))}
                  </div>
                )}
              </>
            )}
          </div>
        ) : (
          <>
            {turns.map(turn => {
              // The turn currently streaming is rendered by the live block below — showing
              // only its user bubble here avoids a duplicate (empty) assistant bubble when a
              // refresh re-attached to a run that already has persisted messages/events.
              if (turn.runId === streamingRunId) {
                return turn.userMessage
                  ? <UserBubble key={turn.runId} message={turn.userMessage} threadId={thread?.id} assets={assets} />
                  : null;
              }
              // Collect events from both the orchestrator run and any searcher child runs
              // so that frames retrieved by the searcher appear in the parent's chat bubble.
              const ownEvents = runEventsByRunId[turn.runId] ?? [];
              const childRunIds = ownEvents
                .filter(e => e.event_type === 'agent_call_started')
                .map(e => e.payload.child_run_id as string)
                .filter(Boolean);
              const allEvents = [
                ...ownEvents,
                ...childRunIds.flatMap(id => runEventsByRunId[id] ?? []),
              ];
              return (
                <TurnRow
                  key={turn.runId}
                  turn={turn}
                  progressEvents={allEvents}
                  onSeekVideo={resolvedOnSeekVideo}
                  threadId={thread?.id}
                  assets={assets}
                />
              );
            })}
            {isStreaming && (
              <>
                {localUserMsg && <UserBubble message={localUserMsg} threadId={thread?.id} assets={assets} />}
                {streamingReasoning && <ThinkingPanel reasoning={streamingReasoning} live />}
                <AssistantBubble
                  progressEvents={streamingRunId ? runEventsByRunId[streamingRunId] ?? [] : []}
                  content={streamingText || null}
                  isStreaming
                  onSeekVideo={resolvedOnSeekVideo}
                />
              </>
            )}
          </>
        )}
        <div ref={bottomRef} />
      </div>

      {/* Composer */}
      {thread && (
        <div style={{ borderTop: '1px solid var(--border)', background: 'var(--panel)', padding: '10px 12px', flexShrink: 0 }}>
          {attachedAssetIds.length > 0 && (
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 8 }}>
              {attachedAssetIds.map(assetId => {
                const asset = assets.find(a => a.id === assetId);
                return (
                  <button
                    key={assetId}
                    type="button"
                    onClick={() => onToggleAsset(assetId)}
                    style={{ display: 'inline-flex', alignItems: 'center', gap: 5, padding: '3px 8px', background: 'var(--raised)', border: '1px solid var(--border)', borderRadius: 7, fontSize: 11, fontWeight: 700, color: 'var(--muted)', cursor: 'pointer' }}
                  >
                    {asset?.title || assetId.slice(0, 8)}
                    <CloseIcon style={{ width: 10, height: 10 }} />
                  </button>
                );
              })}
            </div>
          )}
          <div style={{ display: 'flex', alignItems: 'flex-end', gap: 7 }}>
            <button
              type="button"
              title="Attach image"
              onClick={() => fileInputRef.current?.click()}
              className="icon-button"
              style={{ flexShrink: 0 }}
            >
              <UploadIcon />
            </button>
            <textarea
              ref={composerRef}
              value={draft}
              rows={1}
              placeholder={
                sendLocked
                  ? (isStreaming ? 'Waiting for response…' : 'Answering in another conversation…')
                  : 'Ask a question'
              }
              disabled={sendLocked}
              className="chat-textarea"
              onChange={e => setDraft(e.target.value)}
              onKeyDown={e => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  if (!sendLocked && draft.trim()) onSend();
                }
              }}
              style={{ flex: 1 }}
            />
            {sendLocked && onCancelRun ? (
              <button
                type="button"
                className="send-button"
                onClick={onCancelRun}
                title="Stop this run"
                style={{ flexShrink: 0 }}
              >
                <StopIcon />
              </button>
            ) : (
              <button
                type="button"
                className="send-button"
                disabled={sendLocked || !draft.trim()}
                onClick={onSend}
                style={{ flexShrink: 0 }}
              >
                {sendLocked ? <SpinnerIcon /> : <SendIcon />}
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

function TurnRow({ turn, progressEvents, onSeekVideo, threadId, assets }: { turn: Turn; progressEvents: RunEvent[]; onSeekVideo?: (videoId: string, sec: number) => void; threadId?: string; assets: AgentAsset[] }) {
  const hasContent = turn.assistantMessage || progressEvents.length > 0;
  const pastReasoning = typeof turn.assistantMessage?.metadata?.reasoning === 'string'
    ? (turn.assistantMessage.metadata.reasoning as string)
    : '';
  return (
    <>
      {turn.userMessage && <UserBubble message={turn.userMessage} threadId={threadId} assets={assets} />}
      {pastReasoning && <ThinkingPanel reasoning={pastReasoning} />}
      {hasContent && (
        <AssistantBubble
          progressEvents={progressEvents}
          content={turn.assistantMessage?.content ?? null}
          isStreaming={false}
          onSeekVideo={onSeekVideo}
        />
      )}
    </>
  );
}

function UserBubble({ message, threadId, assets }: { message: AgentMessage; threadId?: string; assets: AgentAsset[] }) {
  const [lightbox, setLightbox] = useState<string | null>(null);
  const isImage = (id: string) => {
    const a = assets.find(x => x.id === id);
    return Boolean(a && (a.kind?.includes('image') ?? false));
  };
  const imageIds = threadId ? message.asset_ids.filter(isImage) : [];
  const chipIds = message.asset_ids.filter(id => !imageIds.includes(id));
  return (
    <div className="fade-up" style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end', gap: 3, marginBottom: 10 }}>
      <div style={{ maxWidth: '74%', background: 'var(--accent-soft)', border: '1px solid var(--accent-line)', borderRadius: '14px 14px 4px 14px', padding: '11px 15px', fontSize: 14, lineHeight: 1.6, color: 'var(--text)', whiteSpace: 'pre-wrap' }}>
        {message.content}
        {threadId && imageIds.length > 0 && (
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginTop: message.content ? 8 : 0 }}>
            {imageIds.map(id => {
              const src = api.assetImageUrl(threadId, id);
              return (
                <img
                  key={id}
                  src={src}
                  alt="attachment"
                  onClick={() => setLightbox(src)}
                  style={{ maxWidth: 240, maxHeight: 240, borderRadius: 8, border: '1px solid var(--border)', objectFit: 'cover', cursor: 'zoom-in', display: 'block' }}
                />
              );
            })}
          </div>
        )}
        {chipIds.length > 0 && (
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4, marginTop: 7 }}>
            {chipIds.map(id => (
              <span key={id} style={{ background: 'rgba(22,163,74,0.1)', border: '1px solid rgba(22,163,74,0.2)', borderRadius: 5, padding: '2px 6px', fontSize: 10, fontWeight: 700, color: 'var(--accent)' }}>
                asset:{id.slice(0, 6)}
              </span>
            ))}
          </div>
        )}
      </div>
      {lightbox && <ImageLightbox src={lightbox} onClose={() => setLightbox(null)} />}
    </div>
  );
}

function ImageLightbox({ src, onClose }: { src: string; onClose: () => void }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose(); };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);
  return (
    <div
      onClick={onClose}
      style={{ position: 'fixed', inset: 0, zIndex: 1000, background: 'rgba(0,0,0,0.8)', display: 'flex', alignItems: 'center', justifyContent: 'center', cursor: 'zoom-out' }}
    >
      <div onClick={e => e.stopPropagation()} style={{ position: 'relative', display: 'inline-block' }}>
        <img src={src} alt="" style={{ maxWidth: '92vw', maxHeight: '90vh', borderRadius: 8, display: 'block', boxShadow: '0 12px 48px rgba(0,0,0,0.5)' }} />
        <button
          type="button"
          onClick={onClose}
          aria-label="Close"
          style={{ position: 'absolute', top: -14, right: -14, background: 'rgba(0,0,0,0.65)', border: '1px solid rgba(255,255,255,0.25)', color: '#fff', borderRadius: '50%', width: 28, height: 28, fontSize: 16, cursor: 'pointer', lineHeight: 1, display: 'flex', alignItems: 'center', justifyContent: 'center' }}
        >
          ×
        </button>
      </div>
    </div>
  );
}

function ThinkingPanel({ reasoning, live }: { reasoning: string; live?: boolean }) {
  // Collapsible chain-of-thought panel. Expanded while live; collapsed once the answer lands.
  const [open, setOpen] = useState(!!live);
  if (!reasoning) return null;
  return (
    <div style={{ margin: '4px 0 8px', border: '1px solid var(--border)', borderRadius: 8, background: 'var(--raised)', overflow: 'hidden' }}>
      <button
        type="button"
        onClick={() => setOpen(v => !v)}
        style={{ display: 'flex', alignItems: 'center', gap: 6, width: '100%', padding: '6px 10px', background: 'transparent', border: 'none', cursor: 'pointer', color: 'var(--muted)', fontSize: 11, fontWeight: 700, letterSpacing: 0.3, textTransform: 'uppercase' }}
      >
        <ChevronDownIcon style={{ width: 9, height: 9, transition: 'transform 0.15s', transform: open ? '' : 'rotate(-90deg)' }} />
        {live && <SpinnerIcon width={10} height={10} style={{ color: 'var(--accent2)', flexShrink: 0 }} />}
        <span>{live ? 'Thinking…' : 'Reasoning'}</span>
      </button>
      {open && (
        <div style={{ padding: '0 10px 8px 10px', fontSize: 12, lineHeight: 1.5, color: 'var(--muted)', fontStyle: 'italic', whiteSpace: 'pre-wrap', maxHeight: 280, overflowY: 'auto' }}>
          {reasoning}
        </div>
      )}
    </div>
  );
}

function AssistantBubble({
  progressEvents,
  content,
  isStreaming,
  onSeekVideo,
}: {
  progressEvents: RunEvent[];
  content: string | null;
  isStreaming: boolean;
  onSeekVideo?: (videoId: string, sec: number) => void;
}) {
  const [progressOpen, setProgressOpen] = useState(isStreaming);
  const visibleEvents = useMemo(() => toProgressEvents(progressEvents), [progressEvents]);
  const hasProgress = visibleEvents.length > 0;
  const liveLabel = liveActivityLabel(visibleEvents[visibleEvents.length - 1]);
  // Terminal outcome for a turn that produced no answer — show WHY instead of an empty
  // bubble (failed runs used to render only the "Failed" chip with no explanation).
  const terminalNote = useMemo(() => {
    for (let i = progressEvents.length - 1; i >= 0; i--) {
      const e = progressEvents[i];
      if (e.event_type === 'run_failed' || e.event_type === 'run_interrupted') {
        return { text: String(e.payload.error ?? 'The run failed unexpectedly.'), isError: true };
      }
      if (e.event_type === 'run_cancelled') return { text: 'Stopped.', isError: false };
    }
    return null;
  }, [progressEvents]);

  // Final wall-time from the event span, shown once done. No live ticking timer — it read
  // from a mount-time start and so reset to 0 whenever the panel remounted (e.g. tab switch).
  const finalDuration = useMemo(() => {
    if (isStreaming || progressEvents.length < 2) return null;
    const ts = progressEvents.map(e => new Date(e.created_at).getTime()).filter(t => !Number.isNaN(t));
    return ts.length < 2 ? null : (Math.max(...ts) - Math.min(...ts)) / 1000;
  }, [isStreaming, progressEvents]);

  return (
    <div className="fade-up" style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-start', gap: 4, marginBottom: 8 }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
        <AssistantLogo />
        <span style={{ fontSize: 11, fontWeight: 600, color: 'var(--accent2)' }}>OpenVideoSearch</span>
      </div>
      <div style={{ maxWidth: '88%', background: 'var(--panel)', border: '1px solid var(--border)', borderRadius: '12px 12px 12px 4px', overflow: 'hidden' }}>
        {hasProgress && (
          <>
            <button
              type="button"
              onClick={() => setProgressOpen(o => !o)}
              style={{
                width: '100%',
                display: 'flex',
                alignItems: 'center',
                gap: 6,
                padding: '7px 14px',
                background: 'rgba(22,163,74,0.05)',
                border: 'none',
                borderBottom: progressOpen ? '1px solid var(--border)' : 'none',
                cursor: 'pointer',
                fontSize: 11,
                fontWeight: 700,
                color: 'var(--accent2)',
                textAlign: 'left',
              }}
            >
              {isStreaming
                ? <SpinnerIcon width={9} height={9} style={{ flexShrink: 0 }} />
                : <ChevronDownIcon style={{ transition: 'transform 0.15s', transform: progressOpen ? '' : 'rotate(-90deg)', width: 10, height: 10, flexShrink: 0 }} />
              }
              <span>{isStreaming ? 'Working…' : 'Steps'}</span>
              <span style={{ fontSize: 10, fontWeight: 500, color: 'var(--muted)', marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: 6 }}>
                {!isStreaming && finalDuration != null && <span style={{ fontVariantNumeric: 'tabular-nums' }}>{finalDuration.toFixed(1)}s</span>}
                <span>
                  {(() => {
                    const toolCount = visibleEvents.filter(e => e.event_type === 'tool_call_completed').length;
                    return toolCount > 0
                      ? `${toolCount} tool call${toolCount !== 1 ? 's' : ''}`
                      : `${visibleEvents.length} step${visibleEvents.length !== 1 ? 's' : ''}`;
                  })()}
                </span>
              </span>
            </button>
            {progressOpen && (
              <div style={{ padding: '6px 14px 8px', display: 'flex', flexDirection: 'column', gap: 0, background: 'rgba(22,163,74,0.02)', borderBottom: '1px solid var(--border)' }}>
                {visibleEvents.map(evt => <ProgressEventRow key={evt.id} event={evt} />)}
              </div>
            )}
          </>
        )}
        <div style={{ padding: '13px 16px', fontSize: 14, lineHeight: 1.7 }}>
          {content ? (
            <MarkdownRenderer content={content} onSeekVideo={onSeekVideo} />
          ) : isStreaming ? (
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7, color: 'var(--muted)', fontSize: 13 }}>
              <SpinnerIcon width={11} height={11} style={{ color: 'var(--accent2)', flexShrink: 0 }} />
              <span className="working-pulse working-dots">{liveLabel}</span>
            </span>
          ) : terminalNote ? (
            <span style={{ color: terminalNote.isError ? '#b91c1c' : 'var(--muted)', fontSize: 13 }}>
              {terminalNote.text}
            </span>
          ) : null}
        </div>
      </div>
    </div>
  );
}

const PROGRESS_EVENT_LABELS: Record<string, string> = {
  run_started: 'Starting',
  model_call_started: 'Context ready',
  agent_call_started: 'Searcher task',
  agent_call_completed: 'Searcher done',
  compaction_inflight: 'Context compacted',
  run_completed: 'Completed',
  run_failed: 'Failed',
  run_cancelled: 'Cancelled',
  run_interrupted: 'Interrupted',
};

const TOOL_LABELS: Record<string, string> = {
  hybrid_search: 'Search',
  scout_corpus: 'Scout',
  read_span: 'Timeline',
  zoom_clip: 'Zoom',
  get_media_info: 'Media info',
  fetch_assets: 'Fetch asset',
  unload_assets: 'Unload assets',
};

function toProgressEvents(events: RunEvent[]) {
  return events.filter(event => {
    if (event.event_type === 'compaction_checked') return event.payload.compacted === true;
    if (event.event_type === 'tool_call_completed') return true;
    return event.event_type in PROGRESS_EVENT_LABELS;
  });
}

// One-line live status for the waiting bubble, from the newest progress event.
function liveActivityLabel(event: RunEvent | undefined): string {
  if (!event) return 'Working';
  if (event.event_type === 'tool_call_completed') {
    const tool = event.payload.tool as string | undefined;
    const label = tool ? (TOOL_LABELS[tool] ?? tool) : 'Tool';
    const q = event.payload.query as string | undefined;
    return q ? `${label} “${q.slice(0, 40)}${q.length > 40 ? '…' : ''}”` : label;
  }
  if (event.event_type === 'model_call_started') return 'Reasoning';
  if (event.event_type === 'agent_call_started') return 'Searcher working';
  return PROGRESS_EVENT_LABELS[event.event_type] ?? 'Working';
}

function ProgressEventRow({ event }: { event: RunEvent }) {
  if (event.event_type === 'tool_call_completed') {
    const tool = event.payload.tool as string | undefined;
    const label = tool ? (TOOL_LABELS[tool] ?? tool) : 'Tool';

    let detail: string | null = null;
    if (tool === 'hybrid_search' || tool === 'scout_corpus') {
      const q = event.payload.query as string | undefined;
      const n = event.payload.hit_count as number | undefined;
      detail = [q ? `"${q.slice(0, 60)}${q.length > 60 ? '…' : ''}"` : null, n != null ? `${n} hits` : null]
        .filter(Boolean).join(' · ');
    } else if (tool === 'read_span') {
      const start = event.payload.start_sec;
      const end = event.payload.end_sec;
      const segs = event.payload.segment_count as number | undefined;
      detail = [start != null && end != null ? `${fmtSec(start as number)}–${fmtSec(end as number)}` : null, segs != null ? `${segs} segs` : null]
        .filter(Boolean).join(' · ');
    } else if (tool === 'get_media_info') {
      const mid = event.payload.media_id as string | undefined;
      detail = mid ?? null;
    } else if (tool === 'zoom_clip') {
      const n = event.payload.frame_count as number | undefined;
      detail = n != null ? `${n} frames` : null;
    }

    return (
      <div style={{ display: 'flex', alignItems: 'baseline', gap: 5, padding: '2px 0 2px 10px', fontSize: 11 }}>
        <span style={{ color: 'var(--accent2)', fontWeight: 700, flexShrink: 0, fontSize: 9 }}>↳</span>
        <span style={{ color: 'var(--accent2)', fontWeight: 600 }}>{label}</span>
        {detail && (
          <span style={{ color: 'var(--dim)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', maxWidth: 220 }}>
            {detail}
          </span>
        )}
      </div>
    );
  }

  if (event.event_type === 'model_call_started') {
    const breakdown = event.payload.sections_breakdown as Record<string, number> | undefined;
    const budget = event.payload.usable_input_budget as number | undefined;
    const estimate = event.payload.token_count_estimate as number | undefined;
    const system = breakdown?.system_overhead ?? 0;
    const total = system + (estimate ?? 0);
    const window = system + (budget ?? 0);
    return (
      <div style={{ padding: '2px 0', fontSize: 11, color: 'var(--muted)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <span style={{ width: 4, height: 4, borderRadius: '50%', background: 'var(--dim)', flexShrink: 0 }} />
          <span>Context</span>
          <span style={{ color: 'var(--text)', fontWeight: 600 }}>{total.toLocaleString()}</span>
          <span style={{ color: 'var(--dim)' }}>/ {window.toLocaleString()} tokens</span>
        </div>
        {breakdown && (
          <div style={{ paddingLeft: 20, marginTop: 2, display: 'flex', flexWrap: 'wrap', gap: '1px 10px' }}>
            {[
              { key: 'system_overhead', label: 'System' },
              { key: 'videos_in_scope', label: 'Media' },
              { key: 'message_history', label: 'History' },
              { key: 'thread_summary', label: 'Summary' },
              { key: 'available_assets_manifest', label: 'Assets' },
              { key: 'current_input', label: 'Input' },
              { key: 'image_tokens', label: 'Images' },
            ].filter(s => (breakdown[s.key] ?? 0) > 0).map(s => (
              <span key={s.key} style={{ fontSize: 10, color: 'var(--dim)' }}>
                {s.label} <strong style={{ color: 'var(--muted)' }}>{breakdown[s.key].toLocaleString()}</strong>
              </span>
            ))}
          </div>
        )}
      </div>
    );
  }

  if (event.event_type === 'agent_call_started') {
    const task = event.payload.task as string | undefined;
    return (
      <div style={{ padding: '2px 0', fontSize: 11, color: 'var(--muted)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <span style={{ width: 4, height: 4, borderRadius: '50%', background: 'var(--dim)', flexShrink: 0 }} />
          <span style={{ color: 'var(--accent2)', fontWeight: 600 }}>Searcher</span>
        </div>
        {task && (
          <div style={{ paddingLeft: 10, marginTop: 2, fontSize: 10, color: 'var(--dim)', fontStyle: 'italic', lineHeight: 1.4 }}>
            {task.length > 120 ? task.slice(0, 120) + '…' : task}
          </div>
        )}
      </div>
    );
  }

  if (event.event_type === 'agent_call_completed') {
    const answer = (event.payload.answer ?? event.payload.note) as string | undefined;
    const findings = event.payload.findings as unknown[] | undefined;
    const assetRefs = event.payload.asset_refs as string[] | undefined;
    const gaps = event.payload.gaps as string[] | undefined;
    return (
      <div style={{ padding: '2px 0', fontSize: 11, color: 'var(--muted)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <span style={{ width: 4, height: 4, borderRadius: '50%', background: 'var(--dim)', flexShrink: 0 }} />
          <span>Searcher done</span>
          {findings && findings.length > 0 && (
            <span style={{ color: 'var(--accent2)', fontWeight: 600, fontSize: 10 }}>{findings.length} findings</span>
          )}
          {assetRefs && assetRefs.length > 0 && (
            <span style={{ color: 'var(--accent2)', fontWeight: 600, fontSize: 10 }}>{assetRefs.length} assets</span>
          )}
        </div>
        {answer && (
          <div style={{ paddingLeft: 10, marginTop: 2, fontSize: 10, color: 'var(--dim)', fontStyle: 'italic' }}>
            {answer.length > 100 ? answer.slice(0, 100) + '…' : answer}
          </div>
        )}
        {gaps && gaps.length > 0 && (
          <div style={{ paddingLeft: 10, marginTop: 1, fontSize: 10, color: 'var(--muted)' }}>
            Caveats: {gaps.slice(0, 2).join(' · ')}{gaps.length > 2 ? ` +${gaps.length - 2}` : ''}
          </div>
        )}
      </div>
    );
  }

  const freed = typeof event.payload.freed_tokens === 'number' ? event.payload.freed_tokens : null;
  const label = event.event_type === 'compaction_checked'
    ? 'Context trimmed'
    : event.event_type === 'compaction_inflight'
      ? `Context compacted${freed != null ? (freed > 0 ? ` (−${(freed / 1000).toFixed(1)}K)` : ' (nothing freed)') : ''}`
      : PROGRESS_EVENT_LABELS[event.event_type] ?? event.event_type;
  const role = typeof event.payload.agent_role === 'string' ? event.payload.agent_role : null;
  return (
    <div style={{ display: 'flex', alignItems: 'center', gap: 6, padding: '2px 0', fontSize: 11, color: 'var(--muted)' }}>
      <span style={{ width: 4, height: 4, borderRadius: '50%', background: 'var(--dim)', flexShrink: 0 }} />
      <span>{label}</span>
      {role && <span style={{ color: 'var(--accent2)', fontWeight: 700, fontSize: 10, textTransform: 'capitalize' }}>{role}</span>}
    </div>
  );
}

function AssistantLogo() {
  return (
    <img src="/mini_logo_OVS_without_background.png" alt="" style={{ width: 18, height: 18, objectFit: 'contain' }} />
  );
}

const CTX_CIRCUMFERENCE = 56.55; // 2 * π * 9

function ContextDonut({
  snapshot,
  open,
  onToggle,
  containerRef,
  runToolItems = [],
}: {
  snapshot: BudgetSnapshot;
  open: boolean;
  onToggle: () => void;
  containerRef: React.RefObject<HTMLDivElement>;
  runToolItems?: { label: string; tokens: number }[];
}) {
  const [runOpen, setRunOpen] = useState(false);
  const breakdown = snapshot.sections_breakdown ?? {};
  const systemOverhead = (breakdown['system_overhead'] as number) ?? 0;
  const usableBudget = snapshot.usable_input_budget ?? 0;
  const totalWindow = systemOverhead + usableBudget;
  const actualInput = snapshot.actual_input_tokens;
  const estimated = snapshot.token_count_estimate ?? 0;
  const displayUsed = actualInput ?? (systemOverhead + estimated);
  const pct = totalWindow > 0 ? Math.min(100, (displayUsed / totalWindow) * 100) : 0;
  const tier = snapshot.budget_tier ?? '';
  const tierColor = TIER_COLOR[tier] ?? 'var(--accent)';

  const sections = SECTION_META
    .map(m => ({ ...m, tokens: (breakdown[m.key] as number) ?? 0 }))
    .filter(s => s.tokens > 0);

  // The breakdown only carries the pre-call estimate (system + history + current input +
  // summary). The actual prompt also includes everything the run accumulated — tool
  // results, the searcher handoff, fetched frames, and the per-call ephemeral tail
  // (assets manifest + media-in-scope + budget status). Surface that gap as its own slice
  // so the slices sum to the displayed total instead of falling ~10k short.
  const knownSum = sections.reduce((a, s) => a + s.tokens, 0);
  const remainder = displayUsed - knownSum;
  const shownSections = (actualInput != null && remainder > 50)
    ? [...sections, { key: 'run_context', label: 'Tool results & tail', color: '#9333EA', tokens: remainder }]
    : sections;

  return (
    <div ref={containerRef} style={{ position: 'relative' }}>
      <button
        type="button"
        onClick={onToggle}
        title={`Context: ${displayUsed.toLocaleString()} / ${totalWindow.toLocaleString()} tokens${actualInput != null ? ' (actual)' : ' (estimated)'}`}
        style={{ background: 'var(--raised)', border: '1px solid var(--border2)', borderRadius: 999, cursor: 'pointer', padding: '3px 10px 3px 5px', display: 'flex', alignItems: 'center', gap: 6 }}
      >
        <svg width="24" height="24" viewBox="0 0 28 28">
          <circle cx="14" cy="14" r="9" fill="none" stroke="var(--border2)" strokeWidth="3.5" />
          <circle
            cx="14" cy="14" r="9"
            fill="none"
            stroke={pct > 0 ? tierColor : 'transparent'}
            strokeWidth="3.5"
            strokeDasharray={`${(pct / 100) * CTX_CIRCUMFERENCE} ${CTX_CIRCUMFERENCE}`}
            strokeLinecap="round"
            transform="rotate(-90 14 14)"
          />
        </svg>
        <span style={{ fontSize: 11, fontWeight: 700, color: 'var(--muted)' }}>Context</span>
        <span style={{ fontSize: 11, fontWeight: 700, color: tierColor, fontVariantNumeric: 'tabular-nums' }}>{Math.round(pct)}%</span>
      </button>
      {open && (
        <div style={{
          position: 'absolute', top: 'calc(100% + 6px)', right: 0, zIndex: 200,
          background: 'var(--panel)', border: '1px solid var(--border)',
          borderRadius: 10, boxShadow: '0 12px 36px rgba(24,24,27,0.18)',
          padding: 14, width: 272,
        }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: 6 }}>
            <span style={{ fontSize: 12, fontWeight: 700, color: 'var(--text)' }}>Active context</span>
            {tier && (
              <span style={{ fontSize: 10, fontWeight: 700, color: tierColor, letterSpacing: '0.04em' }}>
                {tier} · {Math.round(pct)}%
              </span>
            )}
          </div>
          <div style={{ fontSize: 11, color: 'var(--muted)', marginBottom: 8 }}>
            <span style={{ fontWeight: 700, color: 'var(--text)' }}>{displayUsed.toLocaleString()}</span>
            <span style={{ color: 'var(--dim)' }}> / {totalWindow.toLocaleString()} tokens</span>
            {actualInput != null
              ? <span style={{ color: 'var(--accent)', marginLeft: 6, fontSize: 10 }}>actual</span>
              : <span style={{ color: 'var(--dim)', marginLeft: 6, fontSize: 10 }}>estimated</span>
            }
          </div>
          <div className="ctx-bar" style={{ marginBottom: 8 }}>
            {totalWindow > 0 && shownSections.map(s => (
              <div
                key={s.key}
                style={{ width: `${Math.max(0.4, (s.tokens / totalWindow) * 100)}%`, background: s.color }}
                title={`${s.label}: ${s.tokens.toLocaleString()}`}
              />
            ))}
          </div>
          {shownSections.map(s => {
            const expandable = s.key === 'run_context' && runToolItems.length > 0;
            const toolSum = runToolItems.reduce((a, t) => a + t.tokens, 0);
            const tailOverhead = s.tokens - toolSum;
            return (
              <div key={s.key}>
                <div
                  className="ctx-row"
                  onClick={expandable ? () => setRunOpen(o => !o) : undefined}
                  style={expandable ? { cursor: 'pointer' } : undefined}
                >
                  <div className="ctx-dot" style={{ background: s.color }} />
                  <span style={{ flex: 1, fontSize: 11, color: 'var(--muted)' }}>
                    {expandable && <ChevronDownIcon style={{ width: 9, height: 9, marginRight: 4, color: 'var(--dim)', transition: 'transform 0.15s', transform: runOpen ? '' : 'rotate(-90deg)' }} />}
                    {s.label}
                  </span>
                  <strong style={{ fontSize: 11 }}>{s.tokens.toLocaleString()}</strong>
                </div>
                {expandable && runOpen && (
                  <div style={{ paddingLeft: 14 }}>
                    {runToolItems.map(t => (
                      <div key={t.label} className="ctx-row">
                        <span style={{ flex: 1, fontSize: 10, color: 'var(--dim)' }}>{t.label}</span>
                        <span style={{ fontSize: 10, color: 'var(--muted)' }}>{t.tokens.toLocaleString()}</span>
                      </div>
                    ))}
                    {tailOverhead > 0 && (
                      <div className="ctx-row">
                        <span style={{ flex: 1, fontSize: 10, color: 'var(--dim)' }}>manifest, scope &amp; overhead</span>
                        <span style={{ fontSize: 10, color: 'var(--muted)' }}>{tailOverhead.toLocaleString()}</span>
                      </div>
                    )}
                  </div>
                )}
              </div>
            );
          })}
          <div style={{ display: 'flex', borderTop: '1px solid var(--border)', marginTop: 6, paddingTop: 6 }}>
            <span style={{ flex: 1, fontSize: 11, fontWeight: 700, color: 'var(--text)' }}>
              {actualInput != null ? 'Last call total' : 'Estimated total'}
            </span>
            <strong style={{ fontSize: 11 }}>{shownSections.reduce((a, s) => a + s.tokens, 0).toLocaleString()}</strong>
          </div>
        </div>
      )}
    </div>
  );
}
