import { useEffect, useRef, useState } from 'react';
import { api } from '@/lib/api';
import { UploadIcon, CloseIcon, SpinnerIcon } from './icons';

const LANGUAGES = [
  { code: 'en', label: 'English' },
  { code: 'fr', label: 'French' },
  { code: 'es', label: 'Spanish' },
  { code: 'de', label: 'German' },
  { code: 'pt', label: 'Portuguese' },
  { code: 'it', label: 'Italian' },
  { code: 'ar', label: 'Arabic' },
  { code: 'zh', label: 'Chinese' },
  { code: 'ja', label: 'Japanese' },
  { code: 'ko', label: 'Korean' },
  { code: 'ru', label: 'Russian' },
  { code: 'hi', label: 'Hindi' },
];

interface FileEntry {
  id: string;
  file: File;
  language: string;
  uploadProgress: number;
  stage: 'pending' | 'uploading' | 'processing' | 'done' | 'error';
  statusMsg: string;
}

interface Props {
  open: boolean;
  onClose: () => void;
  onUploaded: () => void;
}

function newEntry(file: File): FileEntry {
  return { id: Math.random().toString(36).slice(2), file, language: 'en', uploadProgress: 0, stage: 'pending', statusMsg: '' };
}

function fileKind(f: File): 'video' | 'audio' | 'image' {
  if (f.type.startsWith('image/')) return 'image';
  if (f.type.startsWith('audio/')) return 'audio';
  return 'video';
}

async function getMediaDuration(f: File): Promise<number> {
  const kind = fileKind(f);
  if (kind === 'image') return 0;
  return new Promise(resolve => {
    const url = URL.createObjectURL(f);
    const el = document.createElement(kind === 'audio' ? 'audio' : 'video');
    el.preload = 'metadata';
    el.onloadedmetadata = () => { URL.revokeObjectURL(url); resolve(isFinite(el.duration) ? el.duration : 0); };
    el.onerror = () => { URL.revokeObjectURL(url); resolve(0); };
    el.src = url;
  });
}

export function UploadModal({ open, onClose, onUploaded }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [entries, setEntries] = useState<FileEntry[]>([]);
  const [modalStage, setModalStage] = useState<'select' | 'active' | 'complete'>('select');
  const [isDragOver, setIsDragOver] = useState(false);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && modalStage !== 'active') {
        setEntries([]);
        setModalStage('select');
        onClose();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, modalStage, onClose]);

  if (!open) return null;

  function update(id: string, patch: Partial<FileEntry>) {
    setEntries(prev => prev.map(e => (e.id === id ? { ...e, ...patch } : e)));
  }

  function addFiles(fl: FileList | File[]) {
    const valid = Array.from(fl)
      .filter(f => f.type.startsWith('video/') || f.type.startsWith('audio/') || f.type.startsWith('image/'))
      .map(newEntry);
    if (valid.length > 0) setEntries(prev => [...prev, ...valid]);
  }

  function reset() { setEntries([]); setModalStage('select'); }

  function handleClose() {
    if (modalStage !== 'active') { reset(); onClose(); }
  }

  async function uploadOne(entry: FileEntry) {
    const { id, file, language } = entry;
    try {
      update(id, { stage: 'uploading' });
      const contentType = file.type || 'application/octet-stream';
      const { media_id, presigned_url, s3_key } = await api.uploadRequest(file.name, contentType, file.size, language);

      await new Promise<void>((resolve, reject) => {
        const xhr = new XMLHttpRequest();
        xhr.upload.onprogress = ev => {
          if (ev.lengthComputable) update(id, { uploadProgress: Math.round((ev.loaded / ev.total) * 100) });
        };
        xhr.onload = () => (xhr.status < 300 ? resolve() : reject(new Error(`HTTP ${xhr.status}`)));
        xhr.onerror = () => reject(new Error('Network error'));
        xhr.open('PUT', presigned_url);
        xhr.setRequestHeader('Content-Type', contentType);
        xhr.send(file);
      });

      const durationSec = await getMediaDuration(file);
      await api.completeUpload(media_id, s3_key, durationSec, language);
      update(id, { stage: 'processing', statusMsg: 'Ingestion started…' });

      await new Promise<void>(resolve => {
        const base = (import.meta.env.VITE_API_BASE_URL as string) ?? '';
        const es = new EventSource(`${base}/api/media/${media_id}/status`, {
          withCredentials: true,
        });
        es.onmessage = ev => {
          try {
            const d = JSON.parse(ev.data) as { status: string; stage: string; message: string };
            update(id, { statusMsg: `${d.stage}: ${d.message}` });
            if (d.status === 'ready') { es.close(); update(id, { stage: 'done', statusMsg: '' }); onUploaded(); resolve(); }
            else if (d.status === 'failed') { es.close(); update(id, { stage: 'error', statusMsg: `Failed at ${d.stage}` }); resolve(); }
          } catch { /* ignore malformed SSE frames */ }
        };
        es.onerror = () => { es.close(); update(id, { stage: 'error', statusMsg: 'Lost connection to status stream.' }); resolve(); };
      });
    } catch (e) {
      update(id, { stage: 'error', statusMsg: e instanceof Error ? e.message : 'Upload failed' });
    }
  }

  async function startAll() {
    setModalStage('active');
    await Promise.all(entries.map(uploadOne));
    setModalStage('complete');
  }

  const doneCount = entries.filter(e => e.stage === 'done').length;
  const errorCount = entries.filter(e => e.stage === 'error').length;

  const hasFiles = entries.length > 0;
  const dropZoneBg = isDragOver
    ? 'rgba(22,163,74,0.10)'
    : hasFiles ? 'rgba(22,163,74,0.04)' : 'var(--raised)';
  const dropZoneBorder = isDragOver
    ? 'var(--accent)'
    : hasFiles ? 'var(--accent2)' : 'var(--border2)';

  return (
    <div
      onClick={handleClose}
      style={{
        display: 'flex', position: 'fixed', inset: 0,
        background: 'rgba(24,24,27,0.5)', backdropFilter: 'blur(6px)',
        zIndex: 50, alignItems: 'center', justifyContent: 'center',
      }}
    >
      <div
        onClick={e => e.stopPropagation()}
        style={{
          background: 'var(--panel)', border: '1px solid var(--border)',
          borderRadius: 18, padding: '28px 28px 24px', width: 580, maxHeight: '85vh',
          display: 'flex', flexDirection: 'column',
          boxShadow: '0 32px 80px rgba(24,24,27,0.28), 0 1px 0 rgba(255,255,255,0.8) inset',
        }}
      >
        {/* Header */}
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 20, flexShrink: 0 }}>
          <div>
            <h3 style={{ fontFamily: 'Plus Jakarta Sans, sans-serif', fontSize: 15, fontWeight: 700, margin: '0 0 2px', color: 'var(--text)' }}>
              Upload Media
            </h3>
            <p style={{ margin: 0, fontSize: 11, color: 'var(--muted)' }}>
              Video, audio, or image · multiple files supported
            </p>
          </div>
          {modalStage !== 'active' && (
            <button
              onClick={handleClose}
              style={{ background: 'var(--raised)', border: '1px solid var(--border2)', color: 'var(--muted)', cursor: 'pointer', display: 'flex', alignItems: 'center', borderRadius: 8, padding: 6 }}
            >
              <CloseIcon />
            </button>
          )}
        </div>

        {/* SELECT STAGE */}
        {modalStage === 'select' && (
          <>
            {/* Drop zone */}
            <div
              onDrop={e => { e.preventDefault(); setIsDragOver(false); addFiles(e.dataTransfer.files); }}
              onDragOver={e => { e.preventDefault(); setIsDragOver(true); }}
              onDragEnter={e => { e.preventDefault(); setIsDragOver(true); }}
              onDragLeave={e => { if (!e.currentTarget.contains(e.relatedTarget as Node)) setIsDragOver(false); }}
              onClick={() => inputRef.current?.click()}
              style={{
                border: `2px dashed ${dropZoneBorder}`,
                borderRadius: 12,
                padding: hasFiles ? '18px 20px' : '40px 20px',
                textAlign: 'center', cursor: 'pointer',
                background: dropZoneBg,
                flexShrink: 0,
                transition: 'border-color 0.15s, background 0.15s, padding 0.2s',
                marginBottom: 14,
              }}
            >
              <input ref={inputRef} type="file" accept="video/*,audio/*,image/*" multiple style={{ display: 'none' }}
                onChange={e => { if (e.target.files) addFiles(e.target.files); e.target.value = ''; }} />
              <UploadIcon
                width={isDragOver ? 32 : 26} height={isDragOver ? 32 : 26}
                style={{ margin: '0 auto 10px', display: 'block', transition: 'all 0.15s' }}
                stroke={isDragOver ? 'var(--accent)' : hasFiles ? 'var(--accent2)' : 'var(--muted)'}
              />
              <p style={{ margin: '0 0 4px', fontSize: 13, fontWeight: 600, color: isDragOver ? 'var(--accent)' : hasFiles ? 'var(--accent2)' : 'var(--text)' }}>
                {isDragOver
                  ? 'Drop to add files'
                  : hasFiles
                    ? `${entries.length} file${entries.length !== 1 ? 's' : ''} selected`
                    : 'Drop files here or click to browse'}
              </p>
              {!isDragOver && (
                <p style={{ margin: 0, fontSize: 11, color: 'var(--dim)' }}>
                  {hasFiles ? 'Click to add more' : 'MP4, MKV, MOV, MP3, WAV, JPG, PNG and more'}
                </p>
              )}
            </div>

            {/* File list */}
            {hasFiles && (
              <div style={{ overflowY: 'auto', flex: 1, marginBottom: 16 }}>
                {entries.map(entry => (
                  <div key={entry.id} style={{ display: 'flex', alignItems: 'center', gap: 10, padding: '9px 0', borderBottom: '1px solid var(--border)' }}>
                    <div style={{ flex: 1, minWidth: 0 }}>
                      <p style={{ margin: 0, fontSize: 12.5, fontWeight: 500, color: 'var(--text)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                        {entry.file.name}
                      </p>
                      <p style={{ margin: 0, fontSize: 10.5, color: 'var(--muted)' }}>
                        {(entry.file.size / 1e6).toFixed(1)} MB
                      </p>
                    </div>
                    <select
                      value={entry.language}
                      onChange={e => update(entry.id, { language: e.target.value })}
                      style={{
                        background: 'var(--raised)', border: '1px solid var(--border2)',
                        color: 'var(--text)', fontFamily: 'Plus Jakarta Sans, sans-serif',
                        fontSize: 11, borderRadius: 7, padding: '4px 7px', outline: 'none', flexShrink: 0,
                      }}
                    >
                      {LANGUAGES.map(l => <option key={l.code} value={l.code}>{l.label}</option>)}
                    </select>
                    <button
                      onClick={() => setEntries(prev => prev.filter(e => e.id !== entry.id))}
                      style={{ background: 'none', border: 'none', color: 'var(--muted)', cursor: 'pointer', padding: 2, display: 'flex', alignItems: 'center', flexShrink: 0 }}
                    >
                      <CloseIcon />
                    </button>
                  </div>
                ))}
              </div>
            )}

            <div style={{ display: 'flex', gap: 10, flexShrink: 0, marginTop: hasFiles ? 0 : 'auto' }}>
              <button
                onClick={handleClose}
                style={{
                  flex: 1, background: 'var(--raised)', border: '1px solid var(--border)',
                  color: 'var(--muted)', fontFamily: 'Plus Jakarta Sans, sans-serif',
                  fontSize: 12, fontWeight: 600, borderRadius: 10, padding: '10px 0', cursor: 'pointer',
                }}
              >
                Cancel
              </button>
              <button
                onClick={startAll}
                disabled={!hasFiles}
                style={{
                  flex: 2,
                  background: hasFiles ? 'var(--accent)' : 'var(--dim)',
                  border: 'none', color: '#fff',
                  fontFamily: 'Plus Jakarta Sans, sans-serif',
                  fontSize: 12, fontWeight: 700, borderRadius: 10, padding: '10px 0',
                  cursor: hasFiles ? 'pointer' : 'default',
                  boxShadow: hasFiles ? '0 2px 10px rgba(22,163,74,0.3)' : 'none',
                  transition: 'background 0.15s, box-shadow 0.15s',
                }}
              >
                {hasFiles ? `Upload ${entries.length} file${entries.length !== 1 ? 's' : ''}` : 'Upload'}
              </button>
            </div>
          </>
        )}

        {/* ACTIVE / COMPLETE STAGE */}
        {(modalStage === 'active' || modalStage === 'complete') && (
          <>
            <div style={{ flex: 1, overflowY: 'auto', marginBottom: 16 }}>
              {entries.map(entry => (
                <div key={entry.id} style={{ padding: '12px 0', borderBottom: '1px solid var(--border)' }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: entry.stage === 'uploading' ? 8 : 0 }}>
                    <div style={{ flexShrink: 0, width: 18, display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                      {entry.stage === 'done' && <span style={{ color: '#15803D', fontSize: 14 }}>✓</span>}
                      {entry.stage === 'error' && <span style={{ color: '#DC2626', fontSize: 14 }}>✕</span>}
                      {entry.stage === 'pending' && <span style={{ color: 'var(--dim)', fontSize: 11 }}>—</span>}
                      {(entry.stage === 'uploading' || entry.stage === 'processing') && <SpinnerIcon stroke="var(--accent2)" />}
                    </div>
                    <div style={{ flex: 1, minWidth: 0 }}>
                      <p style={{ margin: 0, fontSize: 12.5, fontWeight: 500, color: 'var(--text)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                        {entry.file.name}
                      </p>
                      <p style={{ margin: 0, fontSize: 11, color: entry.stage === 'error' ? '#DC2626' : 'var(--muted)' }}>
                        {entry.stage === 'uploading' && `Uploading… ${entry.uploadProgress}%`}
                        {entry.stage === 'processing' && (entry.statusMsg || 'Processing…')}
                        {entry.stage === 'done' && 'Ready'}
                        {entry.stage === 'error' && entry.statusMsg}
                        {entry.stage === 'pending' && 'Waiting…'}
                      </p>
                    </div>
                    <span style={{ fontSize: 11, color: 'var(--muted)', flexShrink: 0, fontFamily: 'JetBrains Mono, monospace' }}>
                      {LANGUAGES.find(l => l.code === entry.language)?.label}
                    </span>
                  </div>
                  {entry.stage === 'uploading' && (
                    <div style={{ marginLeft: 28, height: 3, background: 'var(--raised)', borderRadius: 2, overflow: 'hidden' }}>
                      <div style={{
                        height: '100%', width: `${entry.uploadProgress}%`,
                        background: 'var(--accent2)', borderRadius: 2, transition: 'width 0.1s ease',
                      }} />
                    </div>
                  )}
                </div>
              ))}
            </div>

            {modalStage === 'complete' ? (
              <div style={{ flexShrink: 0, textAlign: 'center' }}>
                <p style={{ fontSize: 12, color: 'var(--muted)', marginBottom: 14 }}>
                  {errorCount === 0
                    ? `All ${doneCount} file${doneCount !== 1 ? 's' : ''} ready.`
                    : `${doneCount} ready, ${errorCount} failed.`}
                </p>
                <div style={{ display: 'flex', gap: 10, justifyContent: 'center' }}>
                  <button
                    onClick={reset}
                    style={{
                      background: 'var(--raised)', border: '1px solid var(--border)',
                      color: 'var(--muted)', fontFamily: 'Plus Jakarta Sans, sans-serif',
                      fontSize: 12, fontWeight: 600, borderRadius: 10, padding: '10px 20px', cursor: 'pointer',
                    }}
                  >
                    Upload more
                  </button>
                  <button
                    onClick={() => { reset(); onClose(); }}
                    style={{
                      background: 'var(--accent)', border: 'none', color: '#fff',
                      fontFamily: 'Plus Jakarta Sans, sans-serif', fontSize: 12, fontWeight: 700,
                      borderRadius: 10, padding: '10px 28px', cursor: 'pointer',
                      boxShadow: '0 2px 10px rgba(22,163,74,0.3)',
                    }}
                  >
                    Done
                  </button>
                </div>
              </div>
            ) : (
              <div style={{ flexShrink: 0, textAlign: 'center' }}>
                <button
                  onClick={() => { onUploaded(); reset(); onClose(); }}
                  style={{
                    background: 'var(--raised)', border: '1px solid var(--border2)',
                    color: 'var(--muted)', fontFamily: 'Plus Jakarta Sans, sans-serif',
                    fontSize: 12, borderRadius: 10, padding: '9px 20px', cursor: 'pointer',
                  }}
                >
                  Close and continue in background
                </button>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}
