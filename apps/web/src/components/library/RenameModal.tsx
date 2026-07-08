import { useState, useRef, useEffect } from 'react';
import type { MediaItem } from '@/lib/types';
import { SpinnerIcon } from '../icons';

export function RenameModal({
  video,
  onSave,
  onClose,
}: {
  video: MediaItem;
  onSave: (title: string) => Promise<void>;
  onClose: () => void;
}) {
  const [value, setValue] = useState(video.title);
  const [saving, setSaving] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    inputRef.current?.select();
  }, []);

  async function handleSave() {
    const trimmed = value.trim();
    if (!trimmed || trimmed === video.title) {
      onClose();
      return;
    }
    setSaving(true);
    await onSave(trimmed);
    setSaving(false);
  }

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
          width: 420,
          padding: 24,
          boxShadow: '0 24px 64px rgba(24,24,27,0.22)',
          border: '1px solid var(--border)',
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div
          style={{ fontSize: 15, fontWeight: 700, color: 'var(--text)', marginBottom: 16 }}
        >
          Rename video
        </div>
        <input
          ref={inputRef}
          value={value}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') handleSave();
            if (e.key === 'Escape') onClose();
          }}
          style={{
            width: '100%',
            padding: '9px 12px',
            borderRadius: 7,
            border: '1px solid var(--border2)',
            background: 'var(--raised)',
            color: 'var(--text)',
            fontSize: 13,
            fontFamily: 'Plus Jakarta Sans, sans-serif',
            outline: 'none',
            boxSizing: 'border-box',
          }}
        />
        <div
          style={{ display: 'flex', gap: 8, marginTop: 16, justifyContent: 'flex-end' }}
        >
          <button
            onClick={onClose}
            style={{
              padding: '8px 16px',
              borderRadius: 7,
              background: 'var(--raised)',
              border: '1px solid var(--border)',
              color: 'var(--text)',
              fontSize: 12,
              fontWeight: 600,
              cursor: 'pointer',
              fontFamily: 'Plus Jakarta Sans, sans-serif',
            }}
          >
            Cancel
          </button>
          <button
            onClick={handleSave}
            disabled={saving || !value.trim()}
            style={{
              padding: '8px 16px',
              borderRadius: 7,
              background: 'var(--accent)',
              border: 'none',
              color: '#fff',
              fontSize: 12,
              fontWeight: 700,
              cursor: saving ? 'default' : 'pointer',
              fontFamily: 'Plus Jakarta Sans, sans-serif',
              opacity: saving || !value.trim() ? 0.7 : 1,
              display: 'flex',
              alignItems: 'center',
              gap: 6,
            }}
          >
            {saving && <SpinnerIcon width={10} height={10} stroke="#fff" />}
            Save
          </button>
        </div>
      </div>
    </div>
  );
}
