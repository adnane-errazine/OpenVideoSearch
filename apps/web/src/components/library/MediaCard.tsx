import { useState, useRef, useEffect } from 'react';
import type { MediaItem } from '@/lib/types';
import { FilmIcon, PlayIcon, SpinnerIcon, TrashIcon, WaveformIcon } from '../icons';
import { isProcessing, STAGE_LABELS, STAGE_ORDER, STAGE_PROGRESS, fmtDuration, timeAgo } from './helpers';
import { StatusDot } from './StatusDot';

interface CardProps {
  video: MediaItem;
  selected: boolean;
  onSelect: (id: string) => void;
  onDelete: (id: string) => void;
  onRetry: (id: string) => void;
  onRename: (id: string) => void;
  onShowLogs: (id: string) => void;
  onAddToCollection: (id: string) => void;
}

export function MediaCard({
  video,
  selected,
  onSelect,
  onDelete,
  onRetry,
  onRename,
  onShowLogs,
  onAddToCollection,
}: CardProps) {
  const [hovered, setHovered] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement>(null);
  const processing = isProcessing(video.status);
  const failed = video.status === 'failed';
  const progress = STAGE_PROGRESS[video.status] ?? 0;

  useEffect(() => {
    if (!menuOpen) return;
    function handleClick(e: MouseEvent) {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) setMenuOpen(false);
    }
    document.addEventListener('mousedown', handleClick);
    return () => document.removeEventListener('mousedown', handleClick);
  }, [menuOpen]);

  return (
    <div
      style={{
        background: 'var(--panel)',
        borderRadius: 10,
        border: `${selected ? 2 : 1}px solid ${selected ? 'var(--accent)' : hovered ? 'var(--border2)' : 'var(--border)'}`,
        overflow: 'hidden',
        cursor: 'pointer',
        transition: 'border-color 0.15s, box-shadow 0.15s, transform 0.15s',
        boxShadow: hovered
          ? '0 8px 24px rgba(24,24,27,0.12)'
          : '0 1px 4px rgba(24,24,27,0.06)',
        transform: hovered ? 'translateY(-3px)' : 'none',
        position: 'relative',
      }}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => {
        setHovered(false);
        setMenuOpen(false);
      }}
      onClick={() => onSelect(video.id)}
    >
      {/* Thumbnail (16:9) */}
      <div
        style={{
          width: '100%',
          aspectRatio: '16/9',
          background: '#0f1118',
          position: 'relative',
          overflow: 'hidden',
        }}
      >
        {video.thumbnail_url ? (
          <img
            src={video.thumbnail_url}
            alt=""
            style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'cover' }}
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
            <WaveformIcon width={36} height={36} stroke="rgba(22,163,74,0.45)" />
          </div>
        ) : (
          <div
            style={{
              position: 'absolute',
              inset: 0,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
            }}
          >
            <FilmIcon width={24} height={24} stroke="rgba(255,255,255,0.08)" />
          </div>
        )}

        {video.duration_sec > 0 && (
          <div
            style={{
              position: 'absolute',
              bottom: 7,
              right: 8,
              background: 'rgba(0,0,0,0.75)',
              borderRadius: 4,
              padding: '1px 5px',
              fontSize: 10,
              fontWeight: 700,
              color: '#fff',
              fontFamily: 'JetBrains Mono, monospace',
              letterSpacing: '0.02em',
            }}
          >
            {fmtDuration(video.duration_sec)}
          </div>
        )}

        {hovered && (
          <div
            style={{
              position: 'absolute',
              inset: 0,
              background: 'rgba(0,0,0,0.32)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
            }}
          >
            <div
              style={{
                width: 44,
                height: 44,
                borderRadius: 22,
                background: 'rgba(255,255,255,0.92)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                boxShadow: '0 2px 12px rgba(0,0,0,0.3)',
              }}
            >
              <PlayIcon width={16} height={16} style={{ marginLeft: 3, color: 'var(--accent)' }} />
            </div>
          </div>
        )}
      </div>

      {/* Kebab menu — direct child of the card root so the dropdown is not clipped by
          the thumbnail's overflow:hidden (which hides the Delete item). */}
      {(hovered || menuOpen) && (
        <div
          ref={menuRef}
          style={{ position: 'absolute', top: 6, right: 6, zIndex: 50 }}
          onClick={(e) => {
            e.stopPropagation();
            setMenuOpen((v) => !v);
          }}
        >
          <div
            style={{
              width: 28,
              height: 28,
              borderRadius: 14,
              background: 'rgba(255,255,255,0.9)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              cursor: 'pointer',
              fontSize: 16,
              color: '#374151',
              boxShadow: '0 1px 4px rgba(0,0,0,0.2)',
            }}
          >
            ⋮
          </div>

          {menuOpen && (
            <div
              style={{
                position: 'absolute',
                top: 32,
                right: 0,
                zIndex: 50,
                background: 'var(--panel)',
                borderRadius: 8,
                border: '1px solid var(--border)',
                boxShadow: '0 8px 24px rgba(0,0,0,0.12)',
                minWidth: 160,
                overflow: 'hidden',
              }}
            >
              {[
                {
                  label: 'Rename',
                  icon: '✎',
                  action: () => {
                    setMenuOpen(false);
                    onRename(video.id);
                  },
                },
                {
                  label: 'Add to collection',
                  icon: '🗂',
                  action: () => {
                    setMenuOpen(false);
                    onAddToCollection(video.id);
                  },
                },
                {
                  label: 'Processing logs',
                  icon: '📋',
                  action: () => {
                    setMenuOpen(false);
                    onShowLogs(video.id);
                  },
                },
              ].map((item) => (
                <button
                  key={item.label}
                  onClick={(e) => {
                    e.stopPropagation();
                    item.action();
                  }}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: 8,
                    width: '100%',
                    padding: '9px 14px',
                    background: 'none',
                    border: 'none',
                    cursor: 'pointer',
                    fontSize: 12,
                    color: 'var(--text)',
                    textAlign: 'left',
                    fontFamily: 'Plus Jakarta Sans, sans-serif',
                  }}
                  onMouseEnter={(e) =>
                    (e.currentTarget.style.background = 'var(--raised)')
                  }
                  onMouseLeave={(e) =>
                    (e.currentTarget.style.background = 'none')
                  }
                >
                  <span>{item.icon}</span> {item.label}
                </button>
              ))}
              <div
                style={{
                  height: 1,
                  background: 'var(--border)',
                  margin: '0 10px',
                }}
              />
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  setMenuOpen(false);
                  onDelete(video.id);
                }}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 8,
                  width: '100%',
                  padding: '9px 14px',
                  background: 'none',
                  border: 'none',
                  cursor: 'pointer',
                  fontSize: 12,
                  color: '#dc2626',
                  textAlign: 'left',
                  fontFamily: 'Plus Jakarta Sans, sans-serif',
                }}
                onMouseEnter={(e) =>
                  (e.currentTarget.style.background = 'rgba(220,38,38,0.06)')
                }
                onMouseLeave={(e) =>
                  (e.currentTarget.style.background = 'none')
                }
              >
                <TrashIcon width={11} height={11} stroke="#dc2626" /> Delete
              </button>
            </div>
          )}
        </div>
      )}

      {/* Card body */}
      <div style={{ padding: '10px 12px 12px' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 5 }}>
          <div
            style={{
              fontSize: 13,
              fontWeight: 600,
              color: 'var(--text)',
              flex: 1,
              whiteSpace: 'nowrap',
              overflow: 'hidden',
              textOverflow: 'ellipsis',
            }}
          >
            {video.title}
          </div>
          {selected && (
            <span
              style={{
                flexShrink: 0,
                fontSize: 10,
                fontWeight: 700,
                color: 'var(--accent)',
                background: 'rgba(22,163,74,0.08)',
                border: '1px solid rgba(22,163,74,0.18)',
                borderRadius: 999,
                padding: '3px 6px',
              }}
            >
              Selected
            </span>
          )}
        </div>

        <StatusDot status={video.status} error={video.error_message} />
        {video.status === 'failed' && video.error_message && (
          <div
            title={video.error_message}
            style={{
              marginTop: 4,
              fontSize: 10,
              lineHeight: 1.3,
              color: '#dc2626',
              display: '-webkit-box',
              WebkitLineClamp: 2,
              WebkitBoxOrient: 'vertical',
              overflow: 'hidden',
            }}
          >
            {video.error_message}
          </div>
        )}

        <div
          style={{
            display: 'flex',
            gap: 10,
            marginTop: 6,
            fontSize: 11,
            color: 'var(--muted)',
          }}
        >
          <span style={{ textTransform: 'capitalize' }}>{video.kind}</span>
          {video.language && (
            <>
              <span>·</span>
              <span>{video.language.toUpperCase()}</span>
            </>
          )}
          <span>·</span>
          <span>{timeAgo(video.created_at)}</span>
        </div>

        {processing && (
          <div style={{ marginTop: 8 }}>
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 5,
                marginBottom: 4,
              }}
            >
              <SpinnerIcon width={9} height={9} stroke="var(--accent2)" />
              <span
                style={{
                  fontSize: 9,
                  fontWeight: 700,
                  color: 'var(--accent2)',
                  letterSpacing: '0.07em',
                  textTransform: 'uppercase',
                }}
              >
                {(() => {
                  const idx = STAGE_ORDER.indexOf(video.status as (typeof STAGE_ORDER)[number]);
                  const cur = idx >= 0 ? idx + 1 : 0;
                  return cur > 0
                    ? `${cur}/${STAGE_ORDER.length}: ${STAGE_LABELS[video.status] ?? video.status}`
                    : (STAGE_LABELS[video.status] ?? video.status);
                })()}
              </span>
            </div>
            <div
              style={{
                height: 2,
                background: 'var(--raised)',
                borderRadius: 1,
                overflow: 'hidden',
              }}
            >
              <div
                style={{
                  height: '100%',
                  width: `${progress}%`,
                  background: 'var(--accent2)',
                  borderRadius: 1,
                  transition: 'width 0.6s ease',
                }}
              />
            </div>
          </div>
        )}

        {failed && (
          <div
            style={{
              marginTop: 6,
              fontSize: 10,
              color: '#dc2626',
              background: 'rgba(220,38,38,0.06)',
              borderRadius: 5,
              padding: '4px 7px',
              border: '1px solid rgba(220,38,38,0.15)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 8,
            }}
          >
            <span>Pipeline failed · use logs for details</span>
            <button
              onClick={(e) => {
                e.stopPropagation();
                onRetry(video.id);
              }}
              style={{
                flexShrink: 0,
                display: 'inline-flex',
                alignItems: 'center',
                gap: 4,
                background: '#dc2626',
                color: '#fff',
                border: 'none',
                borderRadius: 5,
                padding: '3px 9px',
                fontSize: 10,
                fontWeight: 700,
                cursor: 'pointer',
                fontFamily: 'Plus Jakarta Sans, sans-serif',
              }}
            >
              ↻ Retry
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
