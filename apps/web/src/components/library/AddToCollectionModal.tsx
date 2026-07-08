import { useState } from 'react';
import type { Collection } from '@/lib/types';
import { api } from '@/lib/api';

export function AddToCollectionModal({
  videoId,
  collections,
  onClose,
  onAdded,
}: {
  videoId: string;
  collections: Collection[];
  onClose: () => void;
  onAdded: () => void;
}) {
  const [adding, setAdding] = useState<string | null>(null);

  async function handleAdd(collectionId: string) {
    setAdding(collectionId);
    try {
      await api.addMediaToCollection(collectionId, videoId);
      onAdded();
      onClose();
    } catch {
      // already in collection or other error — just close
      onClose();
    } finally {
      setAdding(null);
    }
  }

  return (
    <div
      style={{
        position: 'fixed',
        inset: 0,
        zIndex: 200,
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
          width: 360,
          padding: 20,
          boxShadow: '0 24px 64px rgba(24,24,27,0.22)',
          border: '1px solid var(--border)',
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div
          style={{ fontSize: 14, fontWeight: 700, color: 'var(--text)', marginBottom: 12 }}
        >
          Add to collection
        </div>
        {collections.length === 0 ? (
          <p style={{ fontSize: 12, color: 'var(--muted)', margin: 0 }}>
            No collections yet. Create one from the Collections tab.
          </p>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
            {collections.map((c) => (
              <button
                key={c.id}
                onClick={() => handleAdd(c.id)}
                disabled={adding === c.id}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  padding: '8px 12px',
                  borderRadius: 7,
                  background: 'var(--raised)',
                  border: '1px solid var(--border)',
                  cursor: 'pointer',
                  fontFamily: 'Plus Jakarta Sans, sans-serif',
                  opacity: adding === c.id ? 0.7 : 1,
                }}
                onMouseEnter={(e) =>
                  (e.currentTarget.style.background = 'rgba(22,163,74,0.06)')
                }
                onMouseLeave={(e) =>
                  (e.currentTarget.style.background = 'var(--raised)')
                }
              >
                <span style={{ fontSize: 12, fontWeight: 600, color: 'var(--text)' }}>
                  {c.name}
                </span>
                <span style={{ fontSize: 10, color: 'var(--muted)' }}>
                  {c.media_count} items
                </span>
              </button>
            ))}
          </div>
        )}
        <button
          onClick={onClose}
          style={{
            marginTop: 14,
            width: '100%',
            padding: '8px',
            borderRadius: 7,
            background: 'var(--raised)',
            border: '1px solid var(--border)',
            color: 'var(--muted)',
            fontSize: 12,
            cursor: 'pointer',
            fontFamily: 'Plus Jakarta Sans, sans-serif',
          }}
        >
          Cancel
        </button>
      </div>
    </div>
  );
}
