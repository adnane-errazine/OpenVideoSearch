import { useState, useRef, useEffect } from 'react';
import type { Collection, MediaItem } from '@/lib/types';
import {
  ChevronRightIcon,
  CloseIcon,
  FilmIcon,
  ListIcon,
  PencilIcon,
  PlayIcon,
  SearchIcon,
  SpinnerIcon,
  TrashIcon,
  WaveformIcon,
} from './icons';
import { api } from '@/lib/api';
import { APIError, formatError } from '@/lib/errors';
import { ToastContainer, ToastProps } from './Toast';
import { CollectionsPage } from './CollectionsPage';
import {
  AddToCollectionModal,
  LogsModal,
  MediaCard,
  RenameModal,
  StatusDot,
  TranscriptModal,
  fmtDuration,
  isProcessing,
  timeAgo,
} from './library';

// ── Props ──────────────────────────────────────────────────────────────────

interface Props {
  videos: MediaItem[];
  collections: Collection[];
  onUpload: () => void;
  onVideoDeleted: (videoId: string) => void;
  onOpenInChat: (videoId: string) => Promise<void>;
  onVideoRenamed: (videoId: string, title: string) => void;
  onCollectionsChanged: () => void;
}

// ── Detail Panel ───────────────────────────────────────────────────────────

interface PanelProps {
  video: MediaItem;
  onClose: () => void;
  onOpenInChat: (videoId: string) => Promise<void>;
  onOpenTranscript: (video: MediaItem) => void;
  onDelete: (id: string) => void;
  onRename: (id: string) => void;
  onShowLogs: (id: string) => void;
}

function DetailPanel({
  video,
  onClose,
  onOpenInChat,
  onOpenTranscript,
  onDelete,
  onRename,
  onShowLogs,
}: PanelProps) {
  const [opening, setOpening] = useState(false);
  const [viewing, setViewing] = useState(false);
  const [streamUrl, setStreamUrl] = useState<string | null>(null);
  const [streamLoading, setStreamLoading] = useState(false);
  const [streamError, setStreamError] = useState<string | null>(null);
  const panelRef = useRef<HTMLDivElement>(null);
  const previewRef = useRef<HTMLDivElement>(null);
  const failed = video.status === 'failed';
  const ready = video.status === 'ready';

  useEffect(() => {
    setViewing(false);
    setStreamUrl(null);
    setStreamLoading(false);
    setStreamError(null);
  }, [video.id]);

  useEffect(() => {
    if (!viewing) return;
    panelRef.current?.scrollTo({ top: 0, behavior: 'smooth' });
    previewRef.current?.scrollIntoView({ block: 'start', behavior: 'smooth' });
  }, [viewing]);

  async function handleOpenInChat() {
    setOpening(true);
    try {
      await onOpenInChat(video.id);
    } finally {
      setOpening(false);
    }
  }

  async function handleViewVideo() {
    if (!ready) return;
    if (viewing) {
      setViewing(false);
      return;
    }
    if (!streamUrl) {
      setStreamLoading(true);
      setStreamError(null);
      try {
        const data = await api.getStreamUrl(video.id);
        setStreamUrl(data.url);
      } catch (e) {
        if (e instanceof APIError) {
          const { title, message } = formatError(e.detail);
          setStreamError(`${title}: ${message}`);
        } else {
          setStreamError(e instanceof Error ? e.message : 'Failed to load media');
        }
      } finally {
        setStreamLoading(false);
      }
    }
    setViewing(true);
  }

  return (
    <div
      style={{
        width: '100%',
        height: '100%',
        minWidth: 0,
        display: 'flex',
        flexDirection: 'column',
        background: 'var(--panel)',
        overflowY: 'auto',
        overflowX: 'hidden',
        scrollbarGutter: 'stable',
      }}
      ref={panelRef}
    >
      {/* Panel header */}
      <div
        style={{
          padding: '14px 16px',
          borderBottom: '1px solid var(--border)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          flexShrink: 0,
        }}
      >
        <span style={{ fontSize: 13, fontWeight: 700, color: 'var(--text)' }}>
          Media Details
        </span>
        <button
          onClick={onClose}
          aria-label="Close details"
          style={{
            background: 'none',
            border: 'none',
            cursor: 'pointer',
            color: 'var(--muted)',
            lineHeight: 1,
            padding: '2px 4px',
          }}
        >
          <CloseIcon width={14} height={14} />
        </button>
      </div>

      <div
        style={{
          position: 'sticky',
          top: 0,
          zIndex: 1,
          background: 'var(--panel)',
          padding: '12px 16px 0',
        }}
      >
        {/* Preview */}
        <div
          style={{
            height: 'clamp(168px, 24vh, 240px)',
            borderRadius: 8,
            background: '#0f1118',
            position: 'relative',
            overflow: 'hidden',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
          }}
          ref={previewRef}
        >
          {viewing && streamUrl ? (
            <video
              src={streamUrl}
              controls
              autoPlay
              style={{ width: '100%', height: '100%', objectFit: 'contain', background: '#000' }}
            />
          ) : (
            <>
              {video.thumbnail_url ? (
                <img
                  src={video.thumbnail_url}
                  alt=""
                  style={{
                    position: 'absolute',
                    inset: 0,
                    width: '100%',
                    height: '100%',
                    objectFit: 'cover',
                  }}
                />
              ) : video.kind === 'audio' ? (
                <div
                  style={{
                    position: 'absolute',
                    inset: 0,
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    background: 'linear-gradient(135deg, #122118 0%, #0f1a14 100%)',
                  }}
                >
                  <WaveformIcon width={40} height={40} stroke="rgba(22,163,74,0.45)" />
                </div>
              ) : (
                <FilmIcon width={28} height={28} stroke="rgba(255,255,255,0.06)" />
              )}
              <div
                style={{
                  position: 'absolute',
                  inset: 0,
                  background:
                    'linear-gradient(to top, rgba(0,0,0,0.56) 0%, rgba(0,0,0,0.18) 45%, rgba(0,0,0,0.04) 100%)',
                }}
              />
              <div
                style={{
                  position: 'absolute',
                  inset: 'auto 12px 12px 12px',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  gap: 8,
                }}
              >
                <div
                  style={{
                    fontSize: 10,
                    fontWeight: 700,
                    color: 'rgba(255,255,255,0.72)',
                    letterSpacing: '0.08em',
                    textTransform: 'uppercase',
                  }}
                >
                  {ready
                    ? 'Ready to preview'
                    : failed
                      ? 'Preview unavailable'
                      : 'Preview after processing'}
                </div>
                {ready && (
                  <button
                    onClick={handleViewVideo}
                    disabled={streamLoading}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: 6,
                      background: 'rgba(255,255,255,0.92)',
                      color: '#111827',
                      border: 'none',
                      borderRadius: 999,
                      padding: '7px 10px',
                      cursor: streamLoading ? 'default' : 'pointer',
                      fontFamily: 'Plus Jakarta Sans, sans-serif',
                      fontSize: 11,
                      fontWeight: 700,
                    }}
                  >
                    {streamLoading ? (
                      <SpinnerIcon width={11} height={11} stroke="#111827" />
                    ) : (
                      <PlayIcon width={11} height={11} />
                    )}
                    {streamLoading ? 'Loading…' : 'View'}
                  </button>
                )}
              </div>
            </>
          )}
          {streamLoading && (
            <div
              style={{
                position: 'absolute',
                inset: 0,
                background: 'rgba(15,17,24,0.82)',
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                justifyContent: 'center',
                gap: 8,
                color: '#fff',
              }}
            >
              <SpinnerIcon width={18} height={18} stroke="#fff" />
              <span
                style={{
                  fontSize: 11,
                  fontWeight: 700,
                  letterSpacing: '0.08em',
                  textTransform: 'uppercase',
                }}
              >
                Loading video preview
              </span>
            </div>
          )}
          {video.duration_sec > 0 && (
            <div
              style={{
                position: 'absolute',
                top: 7,
                right: 8,
                background: 'rgba(0,0,0,0.75)',
                borderRadius: 4,
                padding: '1px 5px',
                fontSize: 10,
                fontWeight: 700,
                color: '#fff',
                fontFamily: 'JetBrains Mono, monospace',
              }}
            >
              {fmtDuration(video.duration_sec)}
            </div>
          )}
        </div>
      </div>

      {streamError && (
        <div
          style={{
            margin: '10px 16px 0',
            fontSize: 11,
            color: '#dc2626',
            background: 'rgba(220,38,38,0.06)',
            border: '1px solid rgba(220,38,38,0.15)',
            borderRadius: 7,
            padding: '8px 10px',
            lineHeight: 1.45,
          }}
        >
          {streamError}
        </div>
      )}

      {/* Details section */}
      <div style={{ padding: '14px 16px 0' }}>
        <div
          style={{
            fontSize: 9,
            fontWeight: 700,
            letterSpacing: '0.1em',
            textTransform: 'uppercase',
            color: 'var(--accent2)',
            marginBottom: 10,
          }}
        >
          Details
        </div>

        {(
          [
            ['Filename', video.title],
            ['Duration', video.duration_sec > 0 ? fmtDuration(video.duration_sec) : '—'],
            ['Language', video.language ? video.language.toUpperCase() : '—'],
            ['Uploaded', timeAgo(video.created_at)],
          ] as const
        ).map(([label, value]) => (
          <div key={label} style={{ display: 'flex', marginBottom: 10 }}>
            <span
              style={{ width: 90, fontSize: 11, color: 'var(--muted)', flexShrink: 0 }}
            >
              {label}
            </span>
            <span
              style={{
                fontSize: 12,
                color: 'var(--text)',
                fontWeight: 500,
                overflow: 'hidden',
                textOverflow: 'ellipsis',
                whiteSpace: 'nowrap',
              }}
            >
              {value}
            </span>
          </div>
        ))}

        <div style={{ display: 'flex', marginBottom: 10 }}>
          <span style={{ width: 90, fontSize: 11, color: 'var(--muted)', flexShrink: 0 }}>
            Status
          </span>
          <StatusDot status={video.status} error={video.error_message} />
        </div>
      </div>

      <div style={{ height: 1, background: 'var(--border)', margin: '4px 16px 16px' }} />

      {/* Actions section */}
      <div style={{ padding: '0 16px 20px', display: 'flex', flexDirection: 'column', gap: 8 }}>
        <div
          style={{
            fontSize: 9,
            fontWeight: 700,
            letterSpacing: '0.1em',
            textTransform: 'uppercase',
            color: 'var(--accent2)',
            marginBottom: 2,
          }}
        >
          Actions
        </div>

        <button
          onClick={handleOpenInChat}
          disabled={!ready || opening}
          style={{
            width: '100%',
            padding: '10px',
            borderRadius: 8,
            background: ready ? 'var(--accent)' : 'var(--raised)',
            border: 'none',
            color: ready ? '#fff' : 'var(--muted)',
            fontSize: 13,
            fontWeight: 700,
            cursor: ready ? 'pointer' : 'not-allowed',
            fontFamily: 'Plus Jakarta Sans, sans-serif',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            gap: 6,
            boxShadow: ready ? '0 2px 8px rgba(22,163,74,0.2)' : 'none',
            transition: 'opacity 0.12s',
            opacity: opening ? 0.7 : 1,
          }}
        >
          {opening ? <SpinnerIcon width={12} height={12} stroke="#fff" /> : null}
          Open in Conversation
          {ready && !opening && <ChevronRightIcon stroke="#fff" />}
        </button>

        <button
          onClick={handleViewVideo}
          disabled={!ready || streamLoading}
          style={{
            width: '100%',
            padding: '9px 12px',
            borderRadius: 8,
            background: ready ? 'rgba(22,163,74,0.06)' : 'var(--raised)',
            border: `1px solid ${ready ? 'rgba(22,163,74,0.18)' : 'var(--border)'}`,
            color: ready ? 'var(--accent)' : 'var(--muted)',
            fontSize: 12,
            fontWeight: 700,
            cursor: ready ? 'pointer' : 'not-allowed',
            fontFamily: 'Plus Jakarta Sans, sans-serif',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            gap: 6,
            opacity: streamLoading ? 0.7 : 1,
          }}
        >
          {streamLoading ? (
            <SpinnerIcon width={11} height={11} stroke="var(--accent)" />
          ) : null}
          {viewing ? 'Hide' : 'View'}
        </button>

        <button
          onClick={() => onOpenTranscript(video)}
          disabled={!ready}
          style={{
            width: '100%',
            padding: '9px 12px',
            borderRadius: 8,
            background: 'var(--panel)',
            border: '1px solid var(--border2)',
            color: ready ? 'var(--text)' : 'var(--muted)',
            fontSize: 12,
            fontWeight: 700,
            cursor: ready ? 'pointer' : 'not-allowed',
            fontFamily: 'Plus Jakarta Sans, sans-serif',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            gap: 6,
          }}
        >
          View transcript
        </button>

        {(
          [
            {
              label: 'Rename',
              icon: <PencilIcon stroke="var(--text)" />,
              action: () => onRename(video.id),
            },
            {
              label: 'Processing Logs',
              icon: <ListIcon stroke="var(--text)" />,
              action: () => onShowLogs(video.id),
            },
          ] as const
        ).map((item) => (
          <button
            key={item.label}
            onClick={item.action}
            style={{
              width: '100%',
              padding: '8px 12px',
              borderRadius: 7,
              background: 'var(--raised)',
              border: '1px solid var(--border)',
              color: 'var(--text)',
              fontSize: 12,
              fontWeight: 600,
              cursor: 'pointer',
              fontFamily: 'Plus Jakarta Sans, sans-serif',
              display: 'flex',
              alignItems: 'center',
              gap: 7,
              textAlign: 'left',
              transition: 'background 0.1s',
            }}
            onMouseEnter={(e) => (e.currentTarget.style.background = 'var(--border)')}
            onMouseLeave={(e) => (e.currentTarget.style.background = 'var(--raised)')}
          >
            {item.icon} {item.label}
          </button>
        ))}

        <button
          onClick={() => onDelete(video.id)}
          disabled={isProcessing(video.status)}
          style={{
            width: '100%',
            padding: '8px 12px',
            borderRadius: 7,
            background: 'rgba(220,38,38,0.05)',
            border: '1px solid rgba(220,38,38,0.2)',
            color: '#dc2626',
            fontSize: 12,
            fontWeight: 600,
            cursor: isProcessing(video.status) ? 'not-allowed' : 'pointer',
            fontFamily: 'Plus Jakarta Sans, sans-serif',
            display: 'flex',
            alignItems: 'center',
            gap: 7,
            opacity: isProcessing(video.status) ? 0.5 : 1,
            transition: 'background 0.1s',
          }}
          onMouseEnter={(e) => {
            if (!isProcessing(video.status))
              e.currentTarget.style.background = 'rgba(220,38,38,0.1)';
          }}
          onMouseLeave={(e) =>
            (e.currentTarget.style.background = 'rgba(220,38,38,0.05)')
          }
        >
          <TrashIcon width={11} height={11} stroke="#dc2626" /> Delete
        </button>

        {isProcessing(video.status) && (
          <p style={{ fontSize: 10, color: 'var(--muted)', margin: 0, textAlign: 'center' }}>
            Cannot delete while processing
          </p>
        )}
      </div>
    </div>
  );
}

// ── Main page component ────────────────────────────────────────────────────

const FILTER_PILLS = [
  { key: 'all', label: 'All' },
  { key: 'ready', label: 'Ready' },
  { key: 'processing', label: 'Processing' },
  { key: 'failed', label: 'Failed' },
] as const;

export function LibraryPage({
  videos,
  collections,
  onUpload,
  onVideoDeleted,
  onOpenInChat,
  onVideoRenamed,
  onCollectionsChanged,
}: Props) {
  const [tab, setTab] = useState<'videos' | 'collections'>('videos');
  const [search, setSearch] = useState('');
  const [filter, setFilter] = useState<'all' | 'ready' | 'processing' | 'failed'>('all');
  const [sort, setSort] = useState<'newest' | 'oldest' | 'name'>('newest');
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detailOpen, setDetailOpen] = useState(true);
  const [detailWidth, setDetailWidth] = useState(420);
  const [deleting, setDeleting] = useState<Set<string>>(new Set());
  const [toasts, setToasts] = useState<ToastProps[]>([]);
  const [logsVideoId, setLogsVideoId] = useState<string | null>(null);
  const [renameVideoId, setRenameVideoId] = useState<string | null>(null);
  const [transcriptVideoId, setTranscriptVideoId] = useState<string | null>(null);
  const [addToCollectionVideoId, setAddToCollectionVideoId] = useState<string | null>(null);
  const splitRef = useRef<HTMLDivElement>(null);

  function addToast(title: string, message: string) {
    const id = Math.random().toString(36).slice(2);
    setToasts((prev) => [...prev, { id, title, message, type: 'error' }]);
  }

  const filtered = videos
    .filter((v) => {
      if (filter === 'processing' && !isProcessing(v.status)) return false;
      if (filter === 'ready' && v.status !== 'ready') return false;
      if (filter === 'failed' && v.status !== 'failed') return false;
      if (search && !v.title.toLowerCase().includes(search.toLowerCase())) return false;
      return true;
    })
    .sort((a, b) => {
      if (sort === 'newest')
        return new Date(b.created_at).getTime() - new Date(a.created_at).getTime();
      if (sort === 'oldest')
        return new Date(a.created_at).getTime() - new Date(b.created_at).getTime();
      return a.title.localeCompare(b.title);
    });

  useEffect(() => {
    if (filtered.length === 0) {
      setSelectedId(null);
      setDetailOpen(false);
      return;
    }
    if (!selectedId || !filtered.some((v) => v.id === selectedId)) {
      setSelectedId(filtered[0].id);
      setDetailOpen(true);
    }
  }, [filtered, selectedId]);

  function clampDetailWidth(next: number) {
    const total = splitRef.current?.clientWidth ?? 0;
    const max = total > 0 ? Math.min(680, Math.max(360, total * 0.46)) : 680;
    return Math.min(max, Math.max(360, next));
  }

  function handleResizeStart(e: React.MouseEvent<HTMLDivElement>) {
    e.preventDefault();
    const startX = e.clientX;
    const startWidth = detailWidth;

    function onMove(ev: MouseEvent) {
      const delta = startX - ev.clientX;
      setDetailWidth(clampDetailWidth(startWidth + delta));
    }

    function onUp() {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
    }

    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
  }

  async function handleDelete(videoId: string) {
    setDeleting((prev) => new Set(prev).add(videoId));
    try {
      await api.deleteMedia(videoId);
      onVideoDeleted(videoId);
      if (selectedId === videoId) {
        setSelectedId(null);
        setDetailOpen(false);
      }
    } catch (e) {
      if (e instanceof APIError) {
        const { title, message } = formatError(e.detail);
        addToast(title, message);
      } else {
        addToast('Error', e instanceof Error ? e.message : 'Delete failed');
      }
    } finally {
      setDeleting((prev) => {
        const n = new Set(prev);
        n.delete(videoId);
        return n;
      });
    }
  }

  async function handleRetry(videoId: string) {
    try {
      await api.retryIngestion(videoId);
      addToast('Retrying', 'Ingestion restarted — status will update shortly.');
    } catch (e) {
      if (e instanceof APIError) {
        const { title, message } = formatError(e.detail);
        addToast(title, message);
      } else {
        addToast('Error', e instanceof Error ? e.message : 'Retry failed');
      }
    }
  }

  async function handleRename(videoId: string, title: string) {
    try {
      await api.renameMedia(videoId, title);
      onVideoRenamed(videoId, title);
    } catch (e) {
      if (e instanceof APIError) {
        const { title: t, message } = formatError(e.detail);
        addToast(t, message);
      } else {
        addToast('Error', e instanceof Error ? e.message : 'Rename failed');
      }
    } finally {
      setRenameVideoId(null);
    }
  }

  const selectedVideo = videos.find((v) => v.id === selectedId) ?? null;
  const renameVideo = videos.find((v) => v.id === renameVideoId) ?? null;
  const logsVideo = videos.find((v) => v.id === logsVideoId) ?? null;
  const transcriptVideo = videos.find((v) => v.id === transcriptVideoId) ?? null;

  const tabBar = (
    <div
      style={{
        padding: '0 24px',
        borderBottom: '1px solid var(--border)',
        background: 'var(--panel)',
        flexShrink: 0,
        display: 'flex',
        alignItems: 'center',
        gap: 4,
      }}
    >
      {(['videos', 'collections'] as const).map((t) => (
        <button
          key={t}
          onClick={() => setTab(t)}
          style={{
            padding: '12px 4px',
            marginRight: 16,
            background: 'none',
            border: 'none',
            cursor: 'pointer',
            fontSize: 12,
            fontWeight: 700,
            color: tab === t ? 'var(--accent)' : 'var(--muted)',
            borderBottom: `2px solid ${tab === t ? 'var(--accent)' : 'transparent'}`,
            fontFamily: 'Plus Jakarta Sans, sans-serif',
            transition: 'color 0.12s',
          }}
        >
          {t === 'videos' ? 'Library' : 'Collections'}
        </button>
      ))}
    </div>
  );

  if (tab === 'collections') {
    return (
      <div
        style={{
          flex: 1,
          display: 'flex',
          flexDirection: 'column',
          overflow: 'hidden',
          background: 'var(--bg)',
        }}
      >
        {tabBar}
        <CollectionsPage
          collections={collections}
          videos={videos}
          onChanged={onCollectionsChanged}
        />
        <ToastContainer
          toasts={toasts}
          onDismiss={(id) => setToasts((prev) => prev.filter((t) => t.id !== id))}
        />
      </div>
    );
  }

  return (
    <div
      style={{
        flex: 1,
        display: 'flex',
        flexDirection: 'column',
        overflow: 'hidden',
        background: 'var(--bg)',
      }}
    >
      {/* Tab bar + search */}
      <div
        style={{
          padding: '0 24px',
          borderBottom: '1px solid var(--border)',
          background: 'var(--panel)',
          flexShrink: 0,
          display: 'flex',
          alignItems: 'center',
          gap: 4,
        }}
      >
        {(['videos', 'collections'] as const).map((t) => (
          <button
            key={t}
            onClick={() => setTab(t)}
            style={{
              padding: '12px 4px',
              marginRight: 16,
              background: 'none',
              border: 'none',
              cursor: 'pointer',
              fontSize: 12,
              fontWeight: 700,
              color: tab === t ? 'var(--accent)' : 'var(--muted)',
              borderBottom: `2px solid ${tab === t ? 'var(--accent)' : 'transparent'}`,
              fontFamily: 'Plus Jakarta Sans, sans-serif',
              transition: 'color 0.12s',
            }}
          >
            {t === 'videos' ? 'Library' : 'Collections'}
          </button>
        ))}
        <div style={{ flex: 1 }} />
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 6,
            background: 'var(--raised)',
            border: '1px solid var(--border2)',
            borderRadius: 8,
            padding: '6px 10px',
          }}
        >
          <SearchIcon stroke="var(--muted)" />
          <input
            placeholder="Search media…"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            style={{
              background: 'none',
              border: 'none',
              outline: 'none',
              color: 'var(--text)',
              fontSize: 12,
              width: 160,
              fontFamily: 'Plus Jakarta Sans, sans-serif',
            }}
          />
        </div>
        <span style={{ fontSize: 11, color: 'var(--muted)', marginLeft: 8 }}>
          {videos.length} item{videos.length !== 1 ? 's' : ''}
        </span>
      </div>

      {/* Toolbar */}
      <div
        style={{
          padding: '8px 24px',
          borderBottom: '1px solid var(--border)',
          background: 'var(--panel)',
          flexShrink: 0,
          display: 'flex',
          alignItems: 'center',
          gap: 6,
        }}
      >
        {FILTER_PILLS.map((p) => (
          <button
            key={p.key}
            onClick={() => setFilter(p.key)}
            style={{
              padding: '4px 12px',
              borderRadius: 99,
              fontSize: 11,
              fontWeight: 600,
              border: '1px solid transparent',
              background: filter === p.key ? 'var(--accent)' : 'var(--raised)',
              color: filter === p.key ? '#fff' : 'var(--muted)',
              cursor: 'pointer',
              fontFamily: 'Plus Jakarta Sans, sans-serif',
              transition: 'all 0.1s',
            }}
          >
            {p.label}
          </button>
        ))}
        <div style={{ flex: 1 }} />
        <select
          value={sort}
          onChange={(e) => setSort(e.target.value as typeof sort)}
          style={{
            background: 'var(--raised)',
            border: '1px solid var(--border2)',
            color: 'var(--text)',
            fontFamily: 'Plus Jakarta Sans, sans-serif',
            fontSize: 11,
            fontWeight: 600,
            borderRadius: 7,
            padding: '5px 10px',
            cursor: 'pointer',
          }}
        >
          <option value="newest">Newest first</option>
          <option value="oldest">Oldest first</option>
          <option value="name">Name A–Z</option>
        </select>
      </div>

      {/* Main content */}
      {filtered.length === 0 ? (
        <div style={{ flex: 1, overflowY: 'auto', padding: 24 }}>
          <div style={{ padding: '48px 0', textAlign: 'center' }}>
            <FilmIcon width={32} height={32} stroke="var(--dim)" />
            <p style={{ color: 'var(--muted)', fontSize: 13, marginTop: 12 }}>
              {videos.length === 0
                ? 'No media yet — upload to get started.'
                : 'No media match your filter.'}
            </p>
            {videos.length === 0 && (
              <button
                onClick={onUpload}
                style={{
                  marginTop: 10,
                  background: 'var(--accent)',
                  border: 'none',
                  color: '#fff',
                  borderRadius: 8,
                  padding: '9px 14px',
                  cursor: 'pointer',
                  fontFamily: 'Plus Jakarta Sans, sans-serif',
                  fontSize: 12,
                  fontWeight: 700,
                  boxShadow: '0 2px 8px rgba(22,163,74,0.2)',
                }}
              >
                Upload your first file
              </button>
            )}
          </div>
        </div>
      ) : selectedVideo && detailOpen ? (
        <div
          ref={splitRef}
          style={{ flex: 1, minHeight: 0, minWidth: 0, display: 'flex', overflow: 'hidden' }}
        >
          <div
            style={{
              flex: 1,
              minWidth: 0,
              height: '100%',
              overflowY: 'auto',
              overflowX: 'hidden',
              padding: 24,
            }}
          >
            <div
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(auto-fill, minmax(220px, 1fr))',
                gap: 16,
              }}
            >
              {filtered.map((v) => (
                <div
                  key={v.id}
                  style={{ opacity: deleting.has(v.id) ? 0.5 : 1, transition: 'opacity 0.2s' }}
                >
                  <MediaCard
                    video={v}
                    selected={selectedId === v.id}
                    onSelect={(id) => {
                      setSelectedId(id);
                      setDetailOpen(true);
                    }}
                    onDelete={handleDelete}
                    onRetry={handleRetry}
                    onRename={(id) => setRenameVideoId(id)}
                    onShowLogs={(id) => setLogsVideoId(id)}
                    onAddToCollection={(id) => setAddToCollectionVideoId(id)}
                  />
                </div>
              ))}
            </div>
          </div>

          <div
            className="resize-handle"
            onMouseDown={handleResizeStart}
            role="separator"
            aria-orientation="vertical"
            aria-label="Resize video details panel"
          />

          <div
            style={{
              width: detailWidth,
              minWidth: 360,
              maxWidth: '46%',
              height: '100%',
              minHeight: 0,
              overflow: 'hidden',
              borderLeft: '1px solid var(--border)',
              background: 'var(--panel)',
              flexShrink: 0,
            }}
          >
            <DetailPanel
              video={selectedVideo}
              onClose={() => setDetailOpen(false)}
              onOpenInChat={onOpenInChat}
              onOpenTranscript={(video) => setTranscriptVideoId(video.id)}
              onDelete={handleDelete}
              onRename={(id) => setRenameVideoId(id)}
              onShowLogs={(id) => setLogsVideoId(id)}
            />
          </div>
        </div>
      ) : (
        <div style={{ flex: 1, overflowY: 'auto', padding: 24 }}>
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fill, minmax(220px, 1fr))',
              gap: 16,
            }}
          >
            {filtered.map((v) => (
              <div
                key={v.id}
                style={{ opacity: deleting.has(v.id) ? 0.5 : 1, transition: 'opacity 0.2s' }}
              >
                <MediaCard
                  video={v}
                  selected={selectedId === v.id}
                  onSelect={(id) => {
                    setSelectedId(id);
                    setDetailOpen(true);
                  }}
                  onDelete={handleDelete}
                  onRetry={handleRetry}
                  onRename={(id) => setRenameVideoId(id)}
                  onShowLogs={(id) => setLogsVideoId(id)}
                  onAddToCollection={(id) => setAddToCollectionVideoId(id)}
                />
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Modals */}
      {renameVideo && (
        <RenameModal
          video={renameVideo}
          onSave={(title) => handleRename(renameVideo.id, title)}
          onClose={() => setRenameVideoId(null)}
        />
      )}
      {logsVideo && (
        <LogsModal
          videoId={logsVideo.id}
          title={logsVideo.title}
          kind={logsVideo.kind}
          onClose={() => setLogsVideoId(null)}
        />
      )}
      {transcriptVideo && (
        <TranscriptModal video={transcriptVideo} onClose={() => setTranscriptVideoId(null)} />
      )}
      {addToCollectionVideoId && (
        <AddToCollectionModal
          videoId={addToCollectionVideoId}
          collections={collections}
          onClose={() => setAddToCollectionVideoId(null)}
          onAdded={onCollectionsChanged}
        />
      )}

      <ToastContainer
        toasts={toasts}
        onDismiss={(id) => setToasts((prev) => prev.filter((t) => t.id !== id))}
      />
    </div>
  );
}
