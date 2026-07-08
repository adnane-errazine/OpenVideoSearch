import { useEffect, useRef, useState, useCallback } from 'react';
import type { MediaItem, VideoSummary, Chapter, TranscriptWord } from '@/lib/types';
import type { ErrorDetail } from '@/lib/errors';
import { FilmIcon, DownArrowIcon, ChevronDownIcon, GridIcon, SpinnerIcon } from './icons';
import { api } from '@/lib/api';
import { APIError } from '@/lib/errors';
import { ErrorBannerInline } from './ErrorBanner';
import { fmtSec } from '@/lib/format';
import { MarkdownRenderer } from './MarkdownRenderer';

// ── Chapter Bar ───────────────────────────────────────────────────────────────
const CHAPTER_SHADES = [
  { bg: 'rgba(22,163,74,0.22)', played: 'rgba(22,163,74,0.75)' },
  { bg: 'rgba(22,163,74,0.22)', played: 'rgba(22,163,74,0.75)' },
  { bg: 'rgba(124,58,237,0.22)', played: 'rgba(124,58,237,0.75)' },
  { bg: 'rgba(217,119,6,0.22)', played: 'rgba(217,119,6,0.75)' },
  { bg: 'rgba(37,99,235,0.22)', played: 'rgba(37,99,235,0.75)' },
];

function ChapterBar({
  total,
  current,
  chapters,
  onSeek,
}: {
  total: number;
  current: number;
  chapters: Chapter[];
  onSeek: (sec: number) => void;
}) {
  const [tooltip, setTooltip] = useState<{ title: string; x: number } | null>(null);
  const activeIdx = chapters.findIndex(c => current >= c.start_sec && current < c.end_sec);

  function handleClick(e: React.MouseEvent<HTMLDivElement>) {
    const rect = e.currentTarget.getBoundingClientRect();
    const p = (e.clientX - rect.left) / rect.width;
    onSeek(Math.floor(p * total));
  }

  function handleMouseMove(e: React.MouseEvent<HTMLDivElement>) {
    const rect = e.currentTarget.getBoundingClientRect();
    const sec = ((e.clientX - rect.left) / rect.width) * total;
    let hovered: Chapter | null = null;
    for (let i = chapters.length - 1; i >= 0; i--) {
      if (sec >= chapters[i].start_sec) { hovered = chapters[i]; break; }
    }
    setTooltip(hovered ? { title: hovered.title, x: e.clientX - rect.left } : null);
  }

  // A chapter MAP, not a second scrubber: the native <video> controls own the playhead and
  // time readout. Here we only show where chapters begin and which one is playing — click to jump.
  return (
    <div style={{ padding: '6px 12px 7px', background: 'rgba(0,0,0,0.78)', backdropFilter: 'blur(4px)' }}>
      <div style={{ fontSize: 8.5, fontWeight: 700, letterSpacing: '0.1em', textTransform: 'uppercase', color: 'rgba(255,255,255,0.38)', marginBottom: 4 }}>
        Chapters
      </div>
      <div
        style={{ position: 'relative', height: 6, cursor: 'pointer' }}
        onClick={handleClick}
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setTooltip(null)}
      >
        {chapters.map((c, i) => {
          const shade = CHAPTER_SHADES[i % CHAPTER_SHADES.length];
          const pStart = total > 0 ? (c.start_sec / total) * 100 : (i / chapters.length) * 100;
          const pWidth = total > 0 ? ((c.end_sec - c.start_sec) / total) * 100 : 100 / chapters.length;
          const isActive = i === activeIdx;
          return (
            <div
              key={i}
              title={c.title}
              style={{
                position: 'absolute', top: 0, height: '100%',
                left: `${pStart}%`, width: `calc(${pWidth}% - 1px)`,
                borderRadius: 2,
                background: isActive ? shade.played : shade.bg,
                transition: 'background 0.2s',
              }}
            />
          );
        })}
      </div>

      {tooltip && (
        <div style={{
          position: 'absolute', bottom: 22, transform: 'translateX(-50%)',
          left: `calc(12px + ${tooltip.x}px)`,
          background: 'rgba(0,0,0,0.85)', color: '#fff', borderRadius: 5,
          padding: '3px 8px', fontSize: 10, whiteSpace: 'nowrap', pointerEvents: 'none',
          fontFamily: 'Plus Jakarta Sans, sans-serif', fontWeight: 600,
        }}>
          {tooltip.title}
        </div>
      )}
    </div>
  );
}

// ── Section helpers ───────────────────────────────────────────────────────────
function SectionHeader({ label, open, onToggle }: { label: string; open: boolean; onToggle: () => void }) {
  return (
    <div style={{
      position: 'sticky', top: 0, zIndex: 1,
      display: 'flex', alignItems: 'center', justifyContent: 'space-between',
      padding: '8px 12px', borderBottom: '1px solid var(--border)', background: 'var(--panel)',
    }}>
      <span className="label">{label}</span>
      <button
        onClick={onToggle}
        style={{
          background: 'none', border: 'none', cursor: 'pointer', color: 'var(--muted)',
          fontFamily: 'Plus Jakarta Sans, sans-serif', fontSize: 10, fontWeight: 600,
          letterSpacing: '0.05em', display: 'flex', alignItems: 'center', gap: 4,
        }}
      >
        <ChevronDownIcon style={{ transition: 'transform 0.2s', transform: open ? '' : 'rotate(-90deg)' }} />
        {open ? 'Collapse' : 'Expand'}
      </button>
    </div>
  );
}

function SectionPill({ label, open, onActivate }: { label: string; open: boolean; onActivate: () => void }) {
  return (
    <button
      onClick={onActivate}
      style={{
        display: 'inline-flex', alignItems: 'center', gap: 4,
        background: open ? 'var(--accent-soft)' : 'var(--raised)',
        border: `1px solid ${open ? 'var(--accent-line)' : 'var(--border)'}`,
        color: open ? 'var(--accent2)' : 'var(--muted)',
        fontFamily: 'Plus Jakarta Sans, sans-serif', fontSize: 10, fontWeight: 700,
        borderRadius: 20, padding: '3px 10px', cursor: 'pointer', transition: 'all 0.15s',
      }}
    >
      <ChevronDownIcon style={{ width: 9, height: 9, transition: 'transform 0.15s', transform: open ? '' : 'rotate(-90deg)' }} />
      {label}
    </button>
  );
}

// ── Processing placeholder ────────────────────────────────────────────────────
const STATUS_LABELS: Record<string, string> = {
  pending: 'Queued…',
  uploading: 'Uploading…',
  processing: 'Processing…',
  transcribing: 'Transcribing audio…',
  extracting_frames: 'Extracting frames…',
  segmenting: 'Segmenting & analysing…',
  embedding: 'Building search index…',
  video_summary: 'Building summary…',
  failed: 'Processing failed',
};

function ProcessingPlaceholder({ status }: { status: string }) {
  const label = STATUS_LABELS[status] ?? 'Processing…';
  const failed = status === 'failed';

  return (
    <div style={{ width: '100%', height: '100%', background: '#0f1118', display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: 14 }}>
      {/* Shimmer skeleton bars */}
      {!failed && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8, width: '70%', opacity: 0.18 }}>
          <div className="shimmer" style={{ height: 8, borderRadius: 4, background: '#fff' }} />
          <div className="shimmer" style={{ height: 8, borderRadius: 4, background: '#fff', width: '80%' }} />
          <div className="shimmer" style={{ height: 8, borderRadius: 4, background: '#fff', width: '60%' }} />
        </div>
      )}
      <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
        {!failed && <SpinnerIcon stroke="rgba(255,255,255,0.45)" />}
        <span style={{ fontFamily: 'Plus Jakarta Sans, sans-serif', fontSize: 11.5, fontWeight: 600, color: failed ? '#f87171' : 'rgba(255,255,255,0.45)' }}>
          {label}
        </span>
      </div>
    </div>
  );
}

// ── Transcript ─────────────────────────────────────────────────────────────────
interface TranscriptTurn {
  start_sec: number;
  end_sec: number;
  text: string;
}

function groupIntoTurns(words: TranscriptWord[]): TranscriptTurn[] {
  const turns: TranscriptTurn[] = [];
  for (const w of words) {
    const last = turns[turns.length - 1];
    const gap = last ? w.start_sec - last.end_sec : Infinity;
    const wordCount = last ? last.text.split(' ').length : 0;
    if (last && gap < 2 && wordCount < 80) {
      last.text += ' ' + w.word;
      last.end_sec = w.end_sec;
    } else {
      turns.push({ start_sec: w.start_sec, end_sec: w.end_sec, text: w.word });
    }
  }
  return turns;
}

// ── Main VideoPanel ───────────────────────────────────────────────────────────
interface Props {
  convVideos: MediaItem[];
  activeVideoId: string | null;
  onSwitchVideo: (id: string) => void;
  briefings: Record<string, VideoSummary>;
  onOpenLibrary: () => void;
  seekRequest?: { sec: number; nonce: number } | null;
}

export function VideoPanel({
  convVideos,
  activeVideoId,
  onSwitchVideo,
  briefings,
  onOpenLibrary,
  seekRequest,
}: Props) {
  const [playbackSec, setPlaybackSec] = useState(0);
  const [summaryOpen, setSummaryOpen] = useState(true);
  const [chaptersOpen, setChaptersOpen] = useState(false);
  const [trOpen, setTrOpen] = useState(true);
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const [streamUrl, setStreamUrl] = useState<string | null>(null);
  const [streamError, setStreamError] = useState<ErrorDetail | null>(null);
  const [transcript, setTranscript] = useState<TranscriptWord[] | null>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const pendingSeekRef = useRef<number | null>(null);
  const loadedIdRef = useRef<string | null>(null);
  const streamVideoIdRef = useRef<string | null>(null);
  const dropdownRef = useRef<HTMLDivElement>(null);
  // Section refs — used by the section nav pills to scroll-jump.
  const summaryRef = useRef<HTMLDivElement>(null);
  const chaptersRef = useRef<HTMLDivElement>(null);
  const trRef = useRef<HTMLDivElement>(null);
  // Transcript follow — runs against the single shared scroll below the player.
  const scrollRef = useRef<HTMLDivElement>(null);
  const rowRefs = useRef<(HTMLDivElement | null)[]>([]);
  const [following, setFollowing] = useState(true);
  const programmaticRef = useRef(false);

  const activeVideo = convVideos.find(v => v.id === activeVideoId) ?? null;
  const activeBriefing = activeVideo ? briefings[activeVideo.id] ?? null : null;
  const activeChapters = activeBriefing?.chapters ?? [];
  const streamVideoId = activeVideo?.id ?? null;
  // Mirror the current target id into a ref so the seek effect can compare against
  // the *loaded* media without taking streamVideoId as a dependency (which would
  // re-fire a stale seek on a manual dropdown switch).
  streamVideoIdRef.current = streamVideoId;

  // Close dropdown on outside click
  useEffect(() => {
    if (!dropdownOpen) return;
    function handler(e: MouseEvent) {
      if (dropdownRef.current && !dropdownRef.current.contains(e.target as Node)) {
        setDropdownOpen(false);
      }
    }
    document.addEventListener('mousedown', handler);
    return () => document.removeEventListener('mousedown', handler);
  }, [dropdownOpen]);

  useEffect(() => {
    if (!streamVideoId) {
      setStreamUrl(null);
      setStreamError(null);
      return;
    }
    const videoId = streamVideoId;
    (async () => {
      try {
        setStreamError(null);
        const data = await api.getStreamUrl(videoId);
        setStreamUrl(data.url);
      } catch (e) {
        if (e instanceof APIError) {
          setStreamError(e.detail);
        } else {
          setStreamError({
            error: 'Failed to load video',
            error_type: 'StreamError',
            details: e instanceof Error ? e.message : 'Unknown error',
          });
        }
        setStreamUrl(null);
      }
    })();
  }, [streamVideoId]);

  const activeKind = activeVideo?.kind ?? null;
  useEffect(() => {
    if (!streamVideoId || activeKind === 'image') { setTranscript(null); return; }
    const videoId = streamVideoId;
    api.getTranscript(videoId).then(setTranscript).catch(() => setTranscript(null));
  }, [streamVideoId, activeKind]);

  useEffect(() => {
    if (!seekRequest) return;
    const el = videoRef.current;
    // Apply immediately only if the element has the *target* media loaded. When the
    // seek switches videos, streamUrl swaps asynchronously and videoRef still points
    // at the previous (stale) element — seeking it would be lost on reload. In that
    // case defer to onLoadedMetadata via pendingSeekRef so the first click lands.
    if (el && el.readyState >= 1 && loadedIdRef.current === streamVideoIdRef.current) {
      el.currentTime = seekRequest.sec;
    } else {
      pendingSeekRef.current = seekRequest.sec;
    }
  }, [seekRequest]);

  const handleSeek = useCallback((sec: number) => {
    setPlaybackSec(sec);
    if (videoRef.current) videoRef.current.currentTime = sec;
  }, []);

  // ── Transcript turns + active-line follow (shared scroll) ──
  const turns = transcript ? groupIntoTurns(transcript) : [];
  const activeIdx = (() => {
    let best = -1;
    for (let i = 0; i < turns.length; i++) {
      if (turns[i].start_sec <= playbackSec) best = i;
    }
    return best;
  })();

  useEffect(() => {
    // Don't yank on the very first line — keep the summary in view until playback moves.
    if (!following || activeIdx < 1) return;
    const el = rowRefs.current[activeIdx];
    if (el) {
      programmaticRef.current = true;
      el.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
      setTimeout(() => { programmaticRef.current = false; }, 500);
    }
  }, [activeIdx, following]);

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const handler = () => { if (!programmaticRef.current) setFollowing(false); };
    el.addEventListener('scroll', handler, { passive: true });
    return () => el.removeEventListener('scroll', handler);
  }, []);

  useEffect(() => { setFollowing(true); }, [transcript]);

  const resumeFollow = () => {
    programmaticRef.current = true;
    setFollowing(true);
    const el = rowRefs.current[activeIdx >= 0 ? activeIdx : 0];
    if (el) el.scrollIntoView({ block: 'center', behavior: 'smooth' });
    setTimeout(() => { programmaticRef.current = false; }, 500);
  };

  if (convVideos.length === 0) {
    return (
      <div style={{ width: '100%', height: '100%', flexShrink: 0, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: 14, background: 'var(--panel)' }}>
        <div style={{ width: 48, height: 48, borderRadius: 14, background: 'rgba(22,163,74,0.08)', border: '1px solid rgba(22,163,74,0.15)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
          <FilmIcon width={20} height={20} style={{ color: 'var(--accent)', opacity: 0.75 }} />
        </div>
        <p style={{ fontSize: 11, color: 'var(--muted)', textAlign: 'center', maxWidth: 160, lineHeight: 1.6, margin: 0 }}>
          No video playing — cited media will appear here
        </p>
        <button
          onClick={onOpenLibrary}
          style={{ display: 'flex', alignItems: 'center', gap: 5, background: 'var(--raised)', border: '1px solid var(--border2)', color: 'var(--muted)', fontFamily: 'Plus Jakarta Sans, sans-serif', fontSize: 10, fontWeight: 600, borderRadius: 7, padding: '6px 12px', cursor: 'pointer' }}
        >
          <GridIcon width={10} height={10} />
          Open library
        </button>
      </div>
    );
  }

  const totalSec = activeVideo?.duration_sec ?? 0;
  const activeTitle = activeVideo ? activeVideo.title.replace(/\.[^.]+$/, '') : '';
  const activeChapter =
    activeChapters.find(c => playbackSec >= c.start_sec && playbackSec < c.end_sec) ?? activeChapters[0];

  return (
    <div style={{ position: 'relative', display: 'flex', flexDirection: 'column', width: '100%', height: '100%', overflow: 'hidden', background: 'var(--panel)' }}>

      {/* ── Header: video dropdown + CONTEXT toggle ── */}
      <div style={{ display: 'flex', alignItems: 'center', padding: '6px 10px 6px 12px', borderBottom: '1px solid var(--border)', gap: 8, flexShrink: 0 }}>
        {/* Video dropdown */}
        <div style={{ flex: 1, position: 'relative', minWidth: 0 }} ref={dropdownRef}>
          <button
            onClick={() => convVideos.length > 1 && setDropdownOpen(o => !o)}
            style={{
              display: 'flex', alignItems: 'center', gap: 6, width: '100%',
              background: dropdownOpen ? 'var(--raised)' : 'var(--raised)',
              border: '1px solid var(--border2)',
              borderRadius: 7, padding: '5px 8px', cursor: convVideos.length > 1 ? 'pointer' : 'default',
              fontFamily: 'Plus Jakarta Sans, sans-serif', fontSize: 12, fontWeight: 600,
              color: 'var(--text)', textAlign: 'left', transition: 'all 0.12s',
            }}
          >
            <FilmIcon width={11} height={11} stroke="var(--accent2)" />
            <span style={{ flex: 1, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', color: activeTitle ? 'var(--text)' : 'var(--muted)' }}>
              {activeTitle || 'Select a video…'}
            </span>
            {convVideos.length > 1 && (
              <ChevronDownIcon style={{ flexShrink: 0, transition: 'transform 0.15s', transform: dropdownOpen ? 'rotate(180deg)' : '' }} />
            )}
          </button>

          {dropdownOpen && (
            <div style={{
              position: 'absolute', top: 'calc(100% + 4px)', left: 0, right: 0, zIndex: 30,
              background: 'var(--panel)', border: '1px solid var(--border)',
              borderRadius: 9, boxShadow: '0 12px 36px rgba(24,24,27,0.14)', overflow: 'hidden',
            }}>
              {convVideos.map(v => {
                const isActive = v.id === activeVideoId;
                return (
                  <button
                    key={v.id}
                    onClick={() => { onSwitchVideo(v.id); setDropdownOpen(false); }}
                    style={{
                      display: 'flex', alignItems: 'center', gap: 7, width: '100%',
                      background: isActive ? 'rgba(22,163,74,0.07)' : 'none',
                      border: 'none', cursor: 'pointer', padding: '8px 12px', textAlign: 'left',
                      fontFamily: 'Plus Jakarta Sans, sans-serif', fontSize: 12, fontWeight: isActive ? 600 : 500,
                      color: isActive ? 'var(--accent)' : 'var(--text)',
                      transition: 'background 0.1s',
                    }}
                    onMouseEnter={e => { if (!isActive) e.currentTarget.style.background = 'var(--raised)'; }}
                    onMouseLeave={e => { if (!isActive) e.currentTarget.style.background = 'none'; }}
                  >
                    <FilmIcon width={10} height={10} stroke={isActive ? 'var(--accent)' : 'var(--muted)'} />
                    <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      {v.title.replace(/\.[^.]+$/, '')}
                    </span>
                  </button>
                );
              })}
            </div>
          )}
        </div>

      </div>

      {/* ── Player (pinned at top; summary/chapters/transcript scroll below it) ── */}
      <div style={{ position: 'relative', background: '#000', flexShrink: 0 }}>
        <div style={{ position: 'relative', aspectRatio: '16/9', overflow: 'hidden' }}>
          {streamError ? (
            <ErrorBannerInline error={streamError} />
          ) : streamUrl && activeVideo?.kind === 'image' ? (
            <img
              src={streamUrl}
              alt={activeVideo.title}
              style={{ width: '100%', height: '100%', objectFit: 'contain', background: '#000' }}
            />
          ) : streamUrl && activeVideo?.kind === 'audio' ? (
            <div style={{ width: '100%', height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center', padding: '0 24px' }}>
              <audio
                ref={videoRef as unknown as React.RefObject<HTMLAudioElement>}
                src={streamUrl}
                controls
                style={{ width: '100%' }}
                onTimeUpdate={e => setPlaybackSec(e.currentTarget.currentTime)}
                onLoadedMetadata={e => {
                  loadedIdRef.current = streamVideoId;
                  if (pendingSeekRef.current !== null) {
                    e.currentTarget.currentTime = pendingSeekRef.current;
                    pendingSeekRef.current = null;
                  }
                }}
              />
            </div>
          ) : streamUrl ? (
            <video
              ref={videoRef}
              src={streamUrl}
              controls
              style={{ width: '100%', height: '100%', objectFit: 'cover' }}
              onTimeUpdate={e => setPlaybackSec(e.currentTarget.currentTime)}
              onLoadedMetadata={e => {
                loadedIdRef.current = streamVideoId;
                if (pendingSeekRef.current !== null) {
                  e.currentTarget.currentTime = pendingSeekRef.current;
                  pendingSeekRef.current = null;
                }
              }}
            />
          ) : activeVideo && activeVideo.status !== 'ready' ? (
            <ProcessingPlaceholder status={activeVideo.status} />
          ) : (
            <div style={{ width: '100%', height: '100%', background: '#0f1118', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <FilmIcon width={32} height={32} stroke="rgba(255,255,255,0.1)" />
            </div>
          )}
          <div style={{ position: 'absolute', inset: 0, background: 'linear-gradient(to top, rgba(0,0,0,0.55) 0%, transparent 45%)', pointerEvents: 'none' }} />

          {/* Chapter badge */}
          {activeChapter && (
            <div style={{ position: 'absolute', top: 8, left: 10, maxWidth: '70%', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', fontFamily: 'Plus Jakarta Sans, sans-serif', fontSize: 9.5, fontWeight: 600, background: 'rgba(22,163,74,0.7)', color: '#fff', borderRadius: 4, padding: '3px 7px', backdropFilter: 'blur(4px)' }}>
              {activeChapter.title}
            </div>
          )}

        </div>

        {/* Chapter map — only when there's more than one chapter to navigate between */}
        {activeChapters.length > 1 && (
          <ChapterBar
            total={totalSec}
            current={playbackSec}
            chapters={activeChapters}
            onSeek={handleSeek}
          />
        )}
      </div>

      {/* ── Section nav — always visible, shows what's below and jumps to it ── */}
      {activeVideo && (
        <div style={{ display: 'flex', gap: 5, padding: '7px 12px', borderBottom: '1px solid var(--border)', background: 'var(--panel)', flexShrink: 0, flexWrap: 'wrap' }}>
          <SectionPill
            label="Summary"
            open={summaryOpen}
            onActivate={() => { if (!summaryOpen) setSummaryOpen(true); summaryRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }); }}
          />
          {activeChapters.length > 0 && (
            <SectionPill
              label={`Chapters (${activeChapters.length})`}
              open={chaptersOpen}
              onActivate={() => { if (!chaptersOpen) setChaptersOpen(true); chaptersRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }); }}
            />
          )}
          {activeKind !== 'image' && (
            <SectionPill
              label="Transcript"
              open={trOpen}
              onActivate={() => { if (!trOpen) setTrOpen(true); trRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' }); }}
            />
          )}
        </div>
      )}

      {/* ── One scroll: summary / chapters / transcript all flow together ── */}
      <div ref={scrollRef} style={{ flex: 1, minHeight: 0, overflowY: 'auto' }}>

        {/* Summary */}
        {activeVideo && (
          <div ref={summaryRef}>
            <SectionHeader label="Summary" open={summaryOpen} onToggle={() => setSummaryOpen(o => !o)} />
            {summaryOpen && (
              !activeBriefing ? (
                <div style={{ padding: '10px 12px', fontSize: 11, color: 'var(--muted)', borderBottom: '1px solid var(--border)' }}>
                  Waiting for ingestion to complete.
                </div>
              ) : activeBriefing.global_summary ? (
                <div style={{ padding: '8px 12px 10px', fontSize: 11.5, color: 'var(--muted)', lineHeight: 1.55, borderBottom: '1px solid var(--border)' }}>
                  <MarkdownRenderer content={activeBriefing.global_summary} />
                </div>
              ) : null
            )}
          </div>
        )}

        {/* Chapters */}
        {activeChapters.length > 0 && (
          <div ref={chaptersRef}>
            <SectionHeader label={`Chapters (${activeChapters.length})`} open={chaptersOpen} onToggle={() => setChaptersOpen(o => !o)} />
            {chaptersOpen && (
              <div style={{ padding: '6px 12px 10px', display: 'flex', flexDirection: 'column', gap: 3, borderBottom: '1px solid var(--border)' }}>
                {activeChapters.map((ch, i) => (
                  <button
                    key={i}
                    onClick={() => handleSeek(ch.start_sec)}
                    style={{ display: 'flex', alignItems: 'flex-start', gap: 8, background: 'none', border: 'none', cursor: 'pointer', padding: '4px 0', textAlign: 'left', width: '100%' }}
                    onMouseEnter={e => { e.currentTarget.style.opacity = '0.7'; }}
                    onMouseLeave={e => { e.currentTarget.style.opacity = '1'; }}
                  >
                    <span style={{ fontFamily: 'JetBrains Mono, monospace', fontSize: 9.5, color: 'var(--accent2)', minWidth: 32, flexShrink: 0, marginTop: 2 }}>
                      {fmtSec(ch.start_sec)}
                    </span>
                    <span style={{ display: 'flex', flexDirection: 'column', gap: 1, minWidth: 0 }}>
                      <span style={{ fontSize: 11.5, fontWeight: 600, color: 'var(--text)', fontFamily: 'Plus Jakarta Sans, sans-serif', lineHeight: 1.4 }}>{ch.title}</span>
                      {ch.gist && <span style={{ fontSize: 10.5, color: 'var(--muted)', lineHeight: 1.4 }}>{ch.gist}</span>}
                    </span>
                  </button>
                ))}
              </div>
            )}
          </div>
        )}

        {/* Transcript */}
        {activeKind !== 'image' && (
          <div ref={trRef}>
            <SectionHeader label={`Transcript${activeTitle ? ` — ${activeTitle}` : ''}`} open={trOpen} onToggle={() => setTrOpen(o => !o)} />
            {trOpen && (
              transcript === null ? (
                <div style={{ padding: '16px 12px', fontSize: 12, color: 'var(--muted)' }}>Transcript not yet available.</div>
              ) : turns.length === 0 ? (
                <div style={{ padding: '16px 12px', fontSize: 12, color: 'var(--muted)' }}>No transcript data.</div>
              ) : (
                <div style={{ padding: '10px 12px', display: 'flex', flexDirection: 'column', gap: 9 }}>
                  {turns.map((turn, i) => {
                    const isActive = i === activeIdx;
                    return (
                      <div
                        key={i}
                        ref={el => { rowRefs.current[i] = el; }}
                        style={{
                          border: `1px solid ${isActive ? 'var(--accent)' : 'var(--border)'}`,
                          background: isActive ? 'rgba(22,163,74,0.07)' : 'var(--raised)',
                          borderRadius: 10, padding: '10px 12px',
                          transition: 'background 0.2s, border-color 0.2s',
                        }}
                      >
                        <div style={{ display: 'flex', alignItems: 'center', marginBottom: 5 }}>
                          <span style={{ fontFamily: 'JetBrains Mono, monospace', fontSize: 10.5, color: isActive ? 'var(--accent)' : 'var(--muted)' }}>
                            {fmtSec(turn.start_sec)} – {fmtSec(turn.end_sec)}
                          </span>
                        </div>
                        <div style={{ fontSize: 13, lineHeight: 1.7, color: isActive ? 'var(--text)' : 'var(--muted)', fontFamily: 'Plus Jakarta Sans, sans-serif', whiteSpace: 'pre-wrap', wordBreak: 'break-word' }}>
                          {turn.text}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )
            )}
          </div>
        )}
      </div>

      {/* Follow control — floats over the panel while watching */}
      {activeKind !== 'image' && trOpen && turns.length > 0 && (
        <button
          onClick={following ? undefined : resumeFollow}
          style={{
            display: 'flex', position: 'absolute', bottom: 10, right: 16,
            background: following ? 'var(--accent)' : 'var(--panel)',
            border: `1px solid ${following ? 'transparent' : 'var(--border2)'}`,
            color: following ? '#fff' : 'var(--muted)',
            fontFamily: 'Plus Jakarta Sans, sans-serif', fontSize: 10, fontWeight: 700,
            letterSpacing: '0.04em', borderRadius: 20, padding: '5px 12px',
            cursor: following ? 'default' : 'pointer', alignItems: 'center', gap: 5,
            boxShadow: following ? '0 2px 8px rgba(22,163,74,0.25)' : '0 2px 8px rgba(24,24,27,0.12)',
            zIndex: 5, transition: 'all 0.2s',
          }}
        >
          <DownArrowIcon />
          {following ? 'Following' : 'Follow'}
        </button>
      )}
    </div>
  );
}
