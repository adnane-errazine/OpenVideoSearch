import { useEffect, useRef, useState } from 'react';
import type { Collection, MediaItem } from '@/lib/types';
import { api } from '@/lib/api';
import { SpinnerIcon, TrashIcon, PencilIcon, PlusIcon, SearchIcon, FilmIcon, FolderIcon, CloseIcon } from './icons';
import { ToastContainer, ToastProps } from './Toast';

// ── Helpers ────────────────────────────────────────────────────────────────

function pluralItems(n: number) {
  return `${n} item${n === 1 ? '' : 's'}`;
}

// ── Collection Card ────────────────────────────────────────────────────────

function CollectionCard({
  collection,
  videos,
  onClick,
  onRename,
  onDelete,
}: {
  collection: Collection;
  videos: MediaItem[];
  onClick: () => void;
  onRename: (c: Collection) => void;
  onDelete: (id: string) => void;
}) {
  const [hovered, setHovered] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const [memberIds, setMemberIds] = useState<string[]>([]);
  const menuRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!menuOpen) return;
    function handler(e: MouseEvent) {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) setMenuOpen(false);
    }
    document.addEventListener('mousedown', handler);
    return () => document.removeEventListener('mousedown', handler);
  }, [menuOpen]);

  // Fetch membership for the cover; re-fetch when the count changes (add/remove).
  useEffect(() => {
    if (collection.media_count === 0) { setMemberIds([]); return; }
    api.getCollection(collection.id)
      .then(detail => setMemberIds(detail.media_ids))
      .catch(() => setMemberIds([]));
  }, [collection.id, collection.media_count]);

  const coverThumbs = (() => {
    const ordered = collection.cover_media_id
      ? [collection.cover_media_id, ...memberIds.filter(id => id !== collection.cover_media_id)]
      : memberIds;
    return ordered
      .map(id => videos.find(v => v.id === id)?.thumbnail_url)
      .filter((url): url is string => !!url)
      .slice(0, 4);
  })();

  return (
    <div
      style={{
        background: 'var(--panel)',
        borderRadius: 10,
        border: `1px solid ${hovered ? 'var(--border2)' : 'var(--border)'}`,
        overflow: 'hidden',
        cursor: 'pointer',
        transition: 'border-color 0.15s, box-shadow 0.15s, transform 0.15s',
        boxShadow: hovered ? '0 8px 24px rgba(24,24,27,0.12)' : '0 1px 4px rgba(24,24,27,0.06)',
        transform: hovered ? 'translateY(-3px)' : 'none',
        position: 'relative',
      }}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => { setHovered(false); setMenuOpen(false); }}
      onClick={onClick}
    >
      {/* Cover — member thumbnails when available, folder icon otherwise */}
      <div style={{
        width: '100%', aspectRatio: '16/9',
        background: 'linear-gradient(135deg, rgba(22,163,74,0.12) 0%, rgba(21,128,61,0.08) 100%)',
        display: 'flex', alignItems: 'center', justifyContent: 'center',
        position: 'relative', overflow: 'hidden',
      }}>
        {coverThumbs.length >= 4 ? (
          <div style={{
            position: 'absolute', inset: 0, display: 'grid',
            gridTemplateColumns: '1fr 1fr', gridTemplateRows: '1fr 1fr', gap: 1,
          }}>
            {coverThumbs.map((url, i) => (
              <img key={i} src={url} alt="" style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
            ))}
          </div>
        ) : coverThumbs.length > 0 ? (
          <img src={coverThumbs[0]} alt="" style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'cover' }} />
        ) : (
          <FolderIcon width={28} height={28} stroke="var(--accent2)" style={{ opacity: 0.5 }} />
        )}

        {/* three-dot menu */}
        {hovered && (
          <div
            ref={menuRef}
            style={{ position: 'absolute', top: 6, right: 6 }}
            onClick={e => { e.stopPropagation(); setMenuOpen(v => !v); }}
          >
            <div style={{
              width: 28, height: 28, borderRadius: 14,
              background: 'rgba(255,255,255,0.9)',
              display: 'flex', alignItems: 'center', justifyContent: 'center',
              cursor: 'pointer', fontSize: 16, color: '#374151',
              boxShadow: '0 1px 4px rgba(0,0,0,0.2)',
            }}>⋮</div>

            {menuOpen && (
              <div style={{
                position: 'absolute', top: 32, right: 0, zIndex: 50,
                background: 'var(--panel)', borderRadius: 8,
                border: '1px solid var(--border)',
                boxShadow: '0 8px 24px rgba(0,0,0,0.12)',
                minWidth: 150, overflow: 'hidden',
              }}>
                <button onClick={e => { e.stopPropagation(); setMenuOpen(false); onRename(collection); }} style={{
                  display: 'flex', alignItems: 'center', gap: 8,
                  width: '100%', padding: '9px 14px', background: 'none',
                  border: 'none', cursor: 'pointer', fontSize: 12,
                  color: 'var(--text)', textAlign: 'left',
                  fontFamily: 'Plus Jakarta Sans, sans-serif',
                }}
                  onMouseEnter={e => (e.currentTarget.style.background = 'var(--raised)')}
                  onMouseLeave={e => (e.currentTarget.style.background = 'none')}
                >
                  <PencilIcon stroke="var(--text)" /> Rename
                </button>
                <div style={{ height: 1, background: 'var(--border)', margin: '0 10px' }} />
                <button onClick={e => { e.stopPropagation(); setMenuOpen(false); onDelete(collection.id); }} style={{
                  display: 'flex', alignItems: 'center', gap: 8,
                  width: '100%', padding: '9px 14px', background: 'none',
                  border: 'none', cursor: 'pointer', fontSize: 12,
                  color: '#dc2626', textAlign: 'left',
                  fontFamily: 'Plus Jakarta Sans, sans-serif',
                }}
                  onMouseEnter={e => (e.currentTarget.style.background = 'rgba(220,38,38,0.06)')}
                  onMouseLeave={e => (e.currentTarget.style.background = 'none')}
                >
                  <TrashIcon width={11} height={11} stroke="#dc2626" /> Delete
                </button>
              </div>
            )}
          </div>
        )}
      </div>

      <div style={{ padding: '10px 12px 12px' }}>
        <div style={{ fontSize: 13, fontWeight: 600, color: 'var(--text)', marginBottom: 3,
          whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
          {collection.name}
        </div>
        {collection.description && (
          <div style={{ fontSize: 11, color: 'var(--muted)', marginBottom: 4,
            overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
            {collection.description}
          </div>
        )}
        <div style={{ fontSize: 11, color: 'var(--accent2)', fontWeight: 600 }}>
          {pluralItems(collection.media_count)}
        </div>
      </div>
    </div>
  );
}

// ── Create / Rename modal ─────────────────────────────────────────────────

function CollectionFormModal({
  initial,
  title,
  onSave,
  onClose,
}: {
  initial: { name: string; description: string };
  title: string;
  onSave: (name: string, description: string) => Promise<void>;
  onClose: () => void;
}) {
  const [name, setName] = useState(initial.name);
  const [description, setDescription] = useState(initial.description);
  const [saving, setSaving] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => { inputRef.current?.select(); }, []);

  async function handleSave() {
    const n = name.trim();
    if (!n) return;
    setSaving(true);
    try { await onSave(n, description.trim()); }
    finally { setSaving(false); }
  }

  return (
    <div style={{
      position: 'fixed', inset: 0, zIndex: 200,
      background: 'rgba(24,24,27,0.5)', backdropFilter: 'blur(6px)',
      display: 'flex', alignItems: 'center', justifyContent: 'center',
    }} onClick={onClose}>
      <div style={{
        background: 'var(--panel)', borderRadius: 12, width: 420,
        padding: 24, boxShadow: '0 24px 64px rgba(24,24,27,0.22)',
        border: '1px solid var(--border)',
      }} onClick={e => e.stopPropagation()}>
        <div style={{ fontSize: 15, fontWeight: 700, color: 'var(--text)', marginBottom: 16 }}>{title}</div>
        <input
          ref={inputRef}
          placeholder="Collection name"
          value={name}
          onChange={e => setName(e.target.value)}
          onKeyDown={e => { if (e.key === 'Enter') handleSave(); if (e.key === 'Escape') onClose(); }}
          style={{
            width: '100%', padding: '9px 12px', borderRadius: 7,
            border: '1px solid var(--border2)', background: 'var(--raised)',
            color: 'var(--text)', fontSize: 13,
            fontFamily: 'Plus Jakarta Sans, sans-serif',
            outline: 'none', boxSizing: 'border-box', marginBottom: 8,
          }}
        />
        <textarea
          placeholder="Description (optional)"
          value={description}
          onChange={e => setDescription(e.target.value)}
          rows={2}
          style={{
            width: '100%', padding: '9px 12px', borderRadius: 7,
            border: '1px solid var(--border2)', background: 'var(--raised)',
            color: 'var(--text)', fontSize: 12, resize: 'vertical',
            fontFamily: 'Plus Jakarta Sans, sans-serif',
            outline: 'none', boxSizing: 'border-box',
          }}
        />
        <div style={{ display: 'flex', gap: 8, marginTop: 16, justifyContent: 'flex-end' }}>
          <button onClick={onClose} style={{
            padding: '8px 16px', borderRadius: 7, background: 'var(--raised)',
            border: '1px solid var(--border)', color: 'var(--text)',
            fontSize: 12, fontWeight: 600, cursor: 'pointer',
            fontFamily: 'Plus Jakarta Sans, sans-serif',
          }}>Cancel</button>
          <button onClick={handleSave} disabled={saving || !name.trim()} style={{
            padding: '8px 16px', borderRadius: 7, background: 'var(--accent)',
            border: 'none', color: '#fff',
            fontSize: 12, fontWeight: 700,
            cursor: saving || !name.trim() ? 'default' : 'pointer',
            fontFamily: 'Plus Jakarta Sans, sans-serif',
            opacity: saving || !name.trim() ? 0.7 : 1,
            display: 'flex', alignItems: 'center', gap: 6,
          }}>
            {saving && <SpinnerIcon width={10} height={10} stroke="#fff" />}
            Save
          </button>
        </div>
      </div>
    </div>
  );
}

// ── Collection Detail Modal ────────────────────────────────────────────────

function CollectionDetailModal({
  collection,
  videos,
  onClose,
  onChanged,
}: {
  collection: Collection;
  videos: MediaItem[];
  onClose: () => void;
  onChanged: () => void;
}) {
  const [videoIds, setVideoIds] = useState<string[]>([]);
  const [loading, setLoading] = useState(true);
  const [removing, setRemoving] = useState<Set<string>>(new Set());
  const [adding, setAdding] = useState(false);
  const [busy, setBusy] = useState<Set<string>>(new Set());
  const [query, setQuery] = useState('');

  useEffect(() => {
    setLoading(true);
    api.getCollection(collection.id)
      .then(detail => setVideoIds(detail.media_ids))
      .catch(console.error)
      .finally(() => setLoading(false));
  }, [collection.id]);

  async function handleRemove(videoId: string) {
    setRemoving(prev => new Set(prev).add(videoId));
    try {
      await api.removeMediaFromCollection(collection.id, videoId);
      setVideoIds(prev => prev.filter(id => id !== videoId));
      onChanged();
    } catch {
      // ignore — non-critical
    } finally {
      setRemoving(prev => { const n = new Set(prev); n.delete(videoId); return n; });
    }
  }

  async function handleAdd(videoId: string) {
    setBusy(prev => new Set(prev).add(videoId));
    try {
      await api.addMediaToCollection(collection.id, videoId);
      setVideoIds(prev => prev.includes(videoId) ? prev : [...prev, videoId]);
      onChanged();
    } catch {
      // ignore — non-critical
    } finally {
      setBusy(prev => { const n = new Set(prev); n.delete(videoId); return n; });
    }
  }

  const collectionVideos = videoIds.map(id => videos.find(v => v.id === id)).filter(Boolean) as MediaItem[];
  const inCollection = new Set(videoIds);
  const q = query.trim().toLowerCase();
  const addable = videos
    .filter(v => !inCollection.has(v.id))
    .filter(v => !q || v.title.toLowerCase().includes(q));

  return (
    <div style={{
      position: 'fixed', inset: 0, zIndex: 200,
      background: 'rgba(24,24,27,0.5)', backdropFilter: 'blur(6px)',
      display: 'flex', alignItems: 'center', justifyContent: 'center',
    }} onClick={onClose}>
      <div style={{
        background: 'var(--panel)', borderRadius: 12, width: 540,
        maxHeight: '75vh', display: 'flex', flexDirection: 'column',
        boxShadow: '0 24px 64px rgba(24,24,27,0.22)',
        border: '1px solid var(--border)',
      }} onClick={e => e.stopPropagation()}>
        <div style={{
          padding: '16px 20px', borderBottom: '1px solid var(--border)',
          display: 'flex', alignItems: 'center', justifyContent: 'space-between',
        }}>
          <div>
            <div style={{ fontWeight: 700, fontSize: 14, color: 'var(--text)' }}>{collection.name}</div>
            {collection.description && (
              <div style={{ fontSize: 11, color: 'var(--muted)', marginTop: 2 }}>{collection.description}</div>
            )}
          </div>
          <button onClick={onClose} aria-label="Close" style={{
            background: 'none', border: 'none', cursor: 'pointer',
            color: 'var(--muted)', lineHeight: 1, padding: '2px 6px',
          }}><CloseIcon width={14} height={14} /></button>
        </div>
        <div style={{ overflowY: 'auto', flex: 1 }}>
          {loading ? (
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, color: 'var(--muted)', fontSize: 13, padding: '20px' }}>
              <SpinnerIcon stroke="var(--muted)" /> Loading…
            </div>
          ) : collectionVideos.length === 0 ? (
            <p style={{ color: 'var(--muted)', fontSize: 13, padding: '20px' }}>No media in this collection.</p>
          ) : (
            collectionVideos.map(video => (
              <div key={video.id} style={{
                display: 'flex', alignItems: 'center', gap: 12,
                padding: '10px 20px',
                borderBottom: '1px solid var(--border)',
                opacity: removing.has(video.id) ? 0.5 : 1,
                transition: 'opacity 0.2s',
              }}>
                <div style={{
                  width: 48, height: 27, borderRadius: 4,
                  background: '#0f1118', flexShrink: 0, overflow: 'hidden',
                }}>
                  {video.thumbnail_url && (
                    <img src={video.thumbnail_url} alt="" style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
                  )}
                </div>
                <div style={{ flex: 1, minWidth: 0 }}>
                  <div style={{ fontSize: 12, fontWeight: 600, color: 'var(--text)',
                    whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                    {video.title}
                  </div>
                  <div style={{ fontSize: 10, color: 'var(--muted)', marginTop: 1 }}>{video.status}</div>
                </div>
                <button
                  onClick={() => handleRemove(video.id)}
                  disabled={removing.has(video.id)}
                  style={{
                    background: 'none', border: 'none', cursor: 'pointer',
                    color: 'var(--muted)', padding: 4,
                  }}
                  title="Remove from collection"
                >
                  <TrashIcon width={12} height={12} stroke="var(--muted)" />
                </button>
              </div>
            ))
          )}
        </div>

        {/* ── Add media ── */}
        <div style={{ borderTop: '1px solid var(--border)', flexShrink: 0 }}>
          {!adding ? (
            <button
              onClick={() => setAdding(true)}
              style={{
                display: 'flex', alignItems: 'center', gap: 6, width: '100%',
                background: 'none', border: 'none', cursor: 'pointer',
                padding: '12px 20px', color: 'var(--accent)', fontWeight: 600, fontSize: 12,
              }}
            >
              <PlusIcon width={13} height={13} stroke="var(--accent)" /> Add media
            </button>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', maxHeight: '40vh' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, padding: '10px 16px' }}>
                <SearchIcon width={13} height={13} stroke="var(--muted)" />
                <input
                  autoFocus
                  value={query}
                  onChange={e => setQuery(e.target.value)}
                  placeholder="Search media to add…"
                  style={{
                    flex: 1, background: 'var(--raised)', border: '1px solid var(--border2)',
                    borderRadius: 7, padding: '6px 10px', fontSize: 12, color: 'var(--text)',
                  }}
                />
                <button onClick={() => { setAdding(false); setQuery(''); }} style={{
                  background: 'none', border: 'none', cursor: 'pointer', color: 'var(--muted)', fontSize: 12,
                }}>Done</button>
              </div>
              <div style={{ overflowY: 'auto' }}>
                {addable.length === 0 ? (
                  <p style={{ color: 'var(--muted)', fontSize: 12, padding: '8px 20px 16px' }}>
                    {q ? 'No matching media.' : 'All your media is already in this collection.'}
                  </p>
                ) : (
                  addable.map(video => (
                    <button
                      key={video.id}
                      onClick={() => handleAdd(video.id)}
                      disabled={busy.has(video.id)}
                      style={{
                        display: 'flex', alignItems: 'center', gap: 12, width: '100%',
                        padding: '8px 20px', background: 'none', border: 'none',
                        borderBottom: '1px solid var(--border)', cursor: 'pointer', textAlign: 'left',
                        opacity: busy.has(video.id) ? 0.5 : 1,
                      }}
                      onMouseEnter={e => { e.currentTarget.style.background = 'var(--raised)'; }}
                      onMouseLeave={e => { e.currentTarget.style.background = 'none'; }}
                    >
                      <div style={{ width: 40, height: 23, borderRadius: 4, background: '#0f1118', flexShrink: 0, overflow: 'hidden', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                        {video.thumbnail_url
                          ? <img src={video.thumbnail_url} alt="" style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
                          : <FilmIcon width={11} height={11} stroke="var(--muted)" />}
                      </div>
                      <div style={{ flex: 1, minWidth: 0, fontSize: 12, fontWeight: 600, color: 'var(--text)', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                        {video.title}
                      </div>
                      <PlusIcon width={13} height={13} stroke="var(--accent)" />
                    </button>
                  ))
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

// ── Main component ─────────────────────────────────────────────────────────

interface Props {
  collections: Collection[];
  videos: MediaItem[];
  onChanged: () => void;
}

export function CollectionsPage({ collections, videos, onChanged }: Props) {
  const [creating, setCreating] = useState(false);
  const [renaming, setRenaming] = useState<Collection | null>(null);
  const [detailCollection, setDetailCollection] = useState<Collection | null>(null);
  const [deleting, setDeleting] = useState<Set<string>>(new Set());
  const [toasts, setToasts] = useState<ToastProps[]>([]);

  function addToast(title: string, message: string) {
    const id = Math.random().toString(36).slice(2);
    setToasts(prev => [...prev, { id, title, message, type: 'error' }]);
  }

  async function handleCreate(name: string, description: string) {
    try {
      await api.createCollection({ name, description });
      onChanged();
      setCreating(false);
    } catch {
      addToast('Error', 'Failed to create collection');
    }
  }

  async function handleRename(collection: Collection, name: string, description: string) {
    try {
      await api.updateCollection(collection.id, { name, description });
      onChanged();
      setRenaming(null);
    } catch {
      addToast('Error', 'Failed to rename collection');
    }
  }

  async function handleDelete(collectionId: string) {
    setDeleting(prev => new Set(prev).add(collectionId));
    try {
      await api.deleteCollection(collectionId);
      onChanged();
    } catch {
      addToast('Error', 'Failed to delete collection');
    } finally {
      setDeleting(prev => { const n = new Set(prev); n.delete(collectionId); return n; });
    }
  }

  return (
    <div style={{ flex: 1, display: 'flex', flexDirection: 'column', overflow: 'hidden', background: 'var(--bg)' }}>
      {/* Header */}
      <div style={{
        padding: '14px 24px', borderBottom: '1px solid var(--border)',
        background: 'var(--panel)', flexShrink: 0,
        display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12,
      }}>
        <div>
          <h2 style={{ fontFamily: 'Plus Jakarta Sans, sans-serif', fontSize: 15, fontWeight: 700, margin: 0, color: 'var(--text)' }}>
            Collections
          </h2>
          <p style={{ fontSize: 11, color: 'var(--muted)', margin: '2px 0 0' }}>
            {collections.length} collection{collections.length !== 1 ? 's' : ''}
          </p>
        </div>
        <button
          onClick={() => setCreating(true)}
          style={{
            background: 'var(--accent)', border: 'none', color: '#fff',
            borderRadius: 8, padding: '8px 14px', cursor: 'pointer',
            fontFamily: 'Plus Jakarta Sans, sans-serif', fontSize: 12, fontWeight: 700,
            boxShadow: '0 2px 8px rgba(22,163,74,0.2)',
          }}
        >
          + New collection
        </button>
      </div>

      {/* Grid */}
      <div style={{ flex: 1, overflowY: 'auto', padding: 24 }}>
        {collections.length === 0 ? (
          <div style={{ padding: '48px 0', textAlign: 'center' }}>
            <FolderIcon width={32} height={32} stroke="var(--muted)" style={{ opacity: 0.4 }} />
            <p style={{ color: 'var(--muted)', fontSize: 13, marginTop: 12 }}>
              No collections yet — create one to group your media.
            </p>
            <button
              onClick={() => setCreating(true)}
              style={{
                marginTop: 10, background: 'var(--accent)', border: 'none', color: '#fff',
                borderRadius: 8, padding: '9px 14px', cursor: 'pointer',
                fontFamily: 'Plus Jakarta Sans, sans-serif', fontSize: 12, fontWeight: 700,
                boxShadow: '0 2px 8px rgba(22,163,74,0.2)',
              }}
            >
              Create your first collection
            </button>
          </div>
        ) : (
          <div style={{
            display: 'grid',
            gridTemplateColumns: 'repeat(auto-fill, minmax(220px, 1fr))',
            gap: 16,
          }}>
            {collections.map(c => (
              <div key={c.id} style={{ opacity: deleting.has(c.id) ? 0.5 : 1, transition: 'opacity 0.2s' }}>
                <CollectionCard
                  collection={c}
                  videos={videos}
                  onClick={() => setDetailCollection(c)}
                  onRename={setRenaming}
                  onDelete={handleDelete}
                />
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Modals */}
      {creating && (
        <CollectionFormModal
          initial={{ name: '', description: '' }}
          title="New collection"
          onSave={handleCreate}
          onClose={() => setCreating(false)}
        />
      )}
      {renaming && (
        <CollectionFormModal
          initial={{ name: renaming.name, description: renaming.description }}
          title="Rename collection"
          onSave={(name, desc) => handleRename(renaming, name, desc)}
          onClose={() => setRenaming(null)}
        />
      )}
      {detailCollection && (
        <CollectionDetailModal
          collection={detailCollection}
          videos={videos}
          onClose={() => setDetailCollection(null)}
          onChanged={onChanged}
        />
      )}

      <ToastContainer toasts={toasts} onDismiss={id => setToasts(prev => prev.filter(t => t.id !== id))} />
    </div>
  );
}
