import { useState, useEffect } from 'react';
import type { MediaItem, TranscriptWord } from '@/lib/types';
import { CloseIcon, SpinnerIcon } from '../icons';
import { api } from '@/lib/api';
import { APIError, formatError } from '@/lib/errors';
import { fmtSec } from './helpers';

function buildTranscriptBlocks(words: TranscriptWord[]) {
  if (words.length === 0) return [];

  const blocks: Array<{
    startSec: number;
    endSec: number;
    text: string;
  }> = [];

  let startSec = words[0].start_sec;
  let endSec = words[0].end_sec;
  let currentWords: string[] = [words[0].word];

  for (let i = 1; i < words.length; i += 1) {
    const word = words[i];
    const prev = words[i - 1];
    const gap = word.start_sec - prev.end_sec;
    const shouldBreak = gap > 1.5 || currentWords.length >= 80;

    if (shouldBreak) {
      blocks.push({ startSec, endSec, text: currentWords.join(' ') });
      startSec = word.start_sec;
      currentWords = [word.word];
    } else {
      currentWords.push(word.word);
    }
    endSec = word.end_sec;
  }

  blocks.push({
    startSec,
    endSec,
    text: currentWords.join(' '),
  });

  return blocks;
}

export function TranscriptModal({ video, onClose }: { video: MediaItem; onClose: () => void }) {
  const [loading, setLoading] = useState(true);
  const [transcriptBlocks, setTranscriptBlocks] = useState<ReturnType<typeof buildTranscriptBlocks>>(
    [],
  );
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setTranscriptBlocks([]);
    setError(null);

    api
      .getTranscript(video.id)
      .then((words) => {
        if (!cancelled) setTranscriptBlocks(buildTranscriptBlocks(words));
      })
      .catch((e) => {
        if (cancelled) return;
        if (e instanceof APIError) {
          const { title, message } = formatError(e.detail);
          setError(`${title}: ${message}`);
        } else {
          setError(e instanceof Error ? e.message : 'Failed to load transcript');
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [video.id]);

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 100,
        background: 'rgba(24,24,27,0.5)',
        backdropFilter: 'blur(6px)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
      }}
      onClick={onClose}
    >
      <div
        style={{
          background: 'var(--panel)',
          borderRadius: 12,
          width: 760,
          maxWidth: 'min(760px, calc(100vw - 32px))',
          maxHeight: 'min(80vh, calc(100vh - 48px))',
          display: 'flex',
          flexDirection: 'column',
          boxShadow: '0 24px 64px rgba(24,24,27,0.22)',
          border: '1px solid var(--border)',
          overflow: 'hidden',
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div
          style={{
            padding: '16px 20px',
            borderBottom: '1px solid var(--border)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
          }}
        >
          <div>
            <div style={{ fontWeight: 700, fontSize: 14, color: 'var(--text)' }}>Transcript</div>
            <div style={{ fontSize: 11, color: 'var(--muted)', marginTop: 2 }}>{video.title}</div>
          </div>
          <button
            onClick={onClose}
            aria-label="Close"
            style={{
              background: 'none',
              border: 'none',
              cursor: 'pointer',
              color: 'var(--muted)',
              lineHeight: 1,
              padding: '2px 6px',
            }}
          >
            <CloseIcon width={14} height={14} />
          </button>
        </div>
        <div style={{ overflowY: 'auto', padding: '16px 20px', flex: 1 }}>
          {loading ? (
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 8,
                color: 'var(--muted)',
                fontSize: 13,
              }}
            >
              <SpinnerIcon stroke="var(--muted)" /> Loading transcript...
            </div>
          ) : error ? (
            <div
              style={{
                fontSize: 12,
                color: '#dc2626',
                background: 'rgba(220,38,38,0.06)',
                border: '1px solid rgba(220,38,38,0.15)',
                borderRadius: 8,
                padding: '10px 12px',
                whiteSpace: 'pre-wrap',
                lineHeight: 1.5,
              }}
            >
              {error}
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              {transcriptBlocks.map((block, index) => (
                <div
                  key={`${block.startSec}-${index}`}
                  style={{
                    border: '1px solid var(--border)',
                    background: 'var(--raised)',
                    borderRadius: 10,
                    padding: '10px 12px',
                  }}
                >
                  <div style={{ display: 'flex', alignItems: 'center', marginBottom: 6 }}>
                    <span
                      style={{
                        fontSize: 10.5,
                        color: 'var(--muted)',
                        fontFamily: 'JetBrains Mono, monospace',
                        flexShrink: 0,
                      }}
                    >
                      {fmtSec(block.startSec)} - {fmtSec(block.endSec)}
                    </span>
                  </div>
                  <div
                    style={{
                      fontSize: 12.5,
                      lineHeight: 1.75,
                      color: 'var(--text)',
                      fontFamily: 'Plus Jakarta Sans, sans-serif',
                      whiteSpace: 'pre-wrap',
                      wordBreak: 'break-word',
                    }}
                  >
                    {block.text}
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
