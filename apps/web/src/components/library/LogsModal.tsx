import { useState, useEffect } from 'react';
import type { PipelineRun } from '@/lib/types';
import { CloseIcon, SpinnerIcon } from '../icons';
import { api } from '@/lib/api';
import { STAGE_LABELS, timeAgo } from './helpers';

const VIDEO_STAGES = ['transcode', 'asr', 'frames', 'segmenting', 'embedding', 'video_summary'];
const AUDIO_STAGES = ['asr', 'segmenting', 'embedding', 'video_summary'];
const IMAGE_STAGES = ['caption', 'embedding'];

function stageSequence(kind: string): string[] {
  if (kind === 'audio') return AUDIO_STAGES;
  if (kind === 'image') return IMAGE_STAGES;
  return VIDEO_STAGES;
}

export function LogsModal({
  videoId,
  title,
  kind,
  onClose,
}: {
  videoId: string;
  title: string;
  kind: string;
  onClose: () => void;
}) {
  const [runs, setRuns] = useState<PipelineRun[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    api
      .getMediaRuns(videoId)
      .then(setRuns)
      .catch(console.error)
      .finally(() => setLoading(false));
  }, [videoId]);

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
          width: 560,
          maxHeight: '70vh',
          display: 'flex',
          flexDirection: 'column',
          boxShadow: '0 24px 64px rgba(24,24,27,0.22)',
          border: '1px solid var(--border)',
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
            <div style={{ fontWeight: 700, fontSize: 14, color: 'var(--text)' }}>
              Processing Logs
            </div>
            <div style={{ fontSize: 11, color: 'var(--muted)', marginTop: 2 }}>{title}</div>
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
        <div style={{ overflowY: 'auto', padding: '12px 20px', flex: 1 }}>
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
              <SpinnerIcon stroke="var(--muted)" /> Loading…
            </div>
          ) : runs.length === 0 ? (
            <p style={{ color: 'var(--muted)', fontSize: 13 }}>No pipeline runs found.</p>
          ) : (
            runs.map((run, i) => (
              <div
                key={run.id}
                style={{
                  marginBottom: 16,
                  padding: 12,
                  borderRadius: 8,
                  background: 'var(--raised)',
                  border: '1px solid var(--border)',
                }}
              >
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    marginBottom: 8,
                  }}
                >
                  <span style={{ fontSize: 11, fontWeight: 700, color: 'var(--muted)' }}>
                    Run {runs.length - i} · {timeAgo(run.started_at)}
                  </span>
                  <span
                    style={{
                      fontSize: 10,
                      fontWeight: 700,
                      letterSpacing: '0.06em',
                      color:
                        run.status === 'completed'
                          ? '#16a34a'
                          : run.status === 'failed'
                            ? '#dc2626'
                            : 'var(--accent2)',
                    }}
                  >
                    {run.status.toUpperCase()}
                  </span>
                </div>

                {(() => {
                  const seq = stageSequence(kind);
                  const currentIdx = run.current_stage ? seq.indexOf(run.current_stage) : -1;
                  const failedStage = run.status === 'failed'
                    ? seq[currentIdx + 1] ?? seq[0]
                    : null;
                  return (
                    <div style={{ marginBottom: 8 }}>
                      <div
                        style={{
                          fontSize: 10,
                          color: 'var(--muted)',
                          marginBottom: 5,
                          fontWeight: 600,
                          letterSpacing: '0.05em',
                        }}
                      >
                        STAGES
                      </div>
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                        {seq.map((stage) => {
                          const completed = run.stages_run.includes(stage);
                          const isFailed = stage === failedStage;
                          return (
                            <span
                              key={stage}
                              style={{
                                fontSize: 10,
                                fontWeight: 600,
                                padding: '3px 8px',
                                borderRadius: 4,
                                background: completed
                                  ? '#ecfdf5'
                                  : isFailed
                                    ? '#fee2e2'
                                    : 'var(--border)',
                                color: completed
                                  ? '#16a34a'
                                  : isFailed
                                    ? '#dc2626'
                                    : 'var(--muted)',
                                border: isFailed
                                  ? '1px solid #dc2626'
                                  : '1px solid transparent',
                              }}
                            >
                              {isFailed ? '✕ ' : completed ? '✓ ' : ''}
                              {STAGE_LABELS[stage] ?? stage}
                            </span>
                          );
                        })}
                      </div>
                    </div>
                  );
                })()}

                {run.error_message && (
                  <div
                    style={{
                      fontSize: 11,
                      color: '#dc2626',
                      background: 'rgba(220,38,38,0.06)',
                      border: '1px solid rgba(220,38,38,0.15)',
                      borderRadius: 6,
                      padding: '8px 10px',
                      marginTop: 8,
                      fontFamily: 'JetBrains Mono, monospace',
                      wordBreak: 'break-word',
                      lineHeight: 1.4,
                    }}
                  >
                    <div style={{ fontWeight: 600, marginBottom: 4 }}>Error</div>
                    {run.error_message}
                  </div>
                )}

                {run.completed_at && (
                  <div
                    style={{
                      fontSize: 10,
                      color: 'var(--muted)',
                      marginTop: 8,
                      paddingTop: 8,
                      borderTop: '1px solid var(--border)',
                    }}
                  >
                    Completed {timeAgo(run.completed_at)}
                  </div>
                )}
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
