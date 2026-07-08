import { useRef, useState } from 'react';
import type { AgentThread } from '@/lib/types';
import { parseUTC } from '@/lib/format';
import { ChevronDownIcon, FilmIcon, PencilIcon, PlusIcon, SpinnerIcon, TrashIcon } from './icons';

interface Props {
  threads: AgentThread[];
  activeThreadId: string | null;
  onSelectThread: (id: string) => void;
  onNewThread: () => void;
  onUpdateTitle: (id: string, title: string) => void;
  onDeleteThread: (id: string) => void;
}

function fmtAgo(iso: string): string {
  const diff = Date.now() - parseUTC(iso).getTime();
  const mins = Math.floor(diff / 60_000);
  if (mins < 1) return 'just now';
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return `${hrs}h ago`;
  return `${Math.floor(hrs / 24)}d ago`;
}

export function Sidebar({ threads, activeThreadId, onSelectThread, onNewThread, onUpdateTitle, onDeleteThread }: Props) {
  const [collapsed, setCollapsed] = useState(false);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState('');
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const startEdit = (thread: AgentThread) => {
    setEditingId(thread.id);
    setEditingTitle(thread.title || '');
    setTimeout(() => inputRef.current?.select(), 0);
  };

  const commitEdit = () => {
    if (editingId) {
      const title = editingTitle.trim();
      if (title) onUpdateTitle(editingId, title);
    }
    setEditingId(null);
  };

  return (
    <aside style={{ display: 'flex', flexDirection: 'column', height: '100%', borderRight: '1px solid var(--border)', background: 'var(--panel)', overflow: 'hidden' }}>
      {/* Header */}
      <div style={{ display: 'flex', alignItems: 'center', gap: 6, padding: '10px 12px', borderBottom: '1px solid var(--border)', flexShrink: 0 }}>
        <button
          type="button"
          onClick={() => setCollapsed(c => !c)}
          style={{ display: 'flex', alignItems: 'center', gap: 5, background: 'none', border: 'none', cursor: 'pointer', padding: '2px 4px', borderRadius: 4, color: 'var(--muted)', flex: 1, minWidth: 0 }}
        >
          <ChevronDownIcon
            style={{ transform: collapsed ? 'rotate(-90deg)' : 'none', transition: 'transform 0.15s', flexShrink: 0 }}
          />
          <span style={{ fontSize: 10, fontWeight: 700, letterSpacing: '0.08em', textTransform: 'uppercase', color: 'var(--muted)' }}>
            Conversations
          </span>
        </button>
        <button
          type="button"
          onClick={onNewThread}
          title="New conversation"
          style={{ display: 'flex', alignItems: 'center', gap: 4, padding: '3px 8px', background: 'var(--accent)', color: '#fff', border: 'none', borderRadius: 5, cursor: 'pointer', fontSize: 11, fontWeight: 600, flexShrink: 0 }}
        >
          <PlusIcon />
          New
        </button>
      </div>

      {/* Conversation list */}
      {!collapsed && (
        <div style={{ flex: 1, overflowY: 'auto', padding: '6px 8px', display: 'flex', flexDirection: 'column', gap: 2 }}>
          {threads.length === 0 && (
            <div style={{ padding: '24px 8px', textAlign: 'center', color: 'var(--dim)', fontSize: 12 }}>
              No conversations yet.<br />Click New to start.
            </div>
          )}
          {threads.map(thread => {
            const isActive = thread.id === activeThreadId;
            const isEditing = editingId === thread.id;
            const isHovered = hoveredId === thread.id;
            const numCollections = (thread.corpus_collection_ids ?? []).length;
            const numMedia = (thread.corpus_media_ids ?? []).length;
            const scopeLabel = thread.corpus_mode !== 'selected_media'
              ? 'Library'
              : numCollections > 0 && numMedia > 0
                ? `${numCollections} col. + ${numMedia} item${numMedia === 1 ? '' : 's'}`
                : numCollections > 0
                  ? `${numCollections} collection${numCollections === 1 ? '' : 's'}`
                  : numMedia > 0
                    ? `${numMedia} item${numMedia === 1 ? '' : 's'}`
                    : 'Library';

            return (
              <div
                key={thread.id}
                onClick={() => !isEditing && onSelectThread(thread.id)}
                onMouseEnter={() => setHoveredId(thread.id)}
                onMouseLeave={() => setHoveredId(null)}
                style={{
                  position: 'relative',
                  padding: '7px 9px',
                  borderRadius: 6,
                  cursor: 'pointer',
                  borderLeft: isActive ? '2px solid var(--accent)' : '2px solid transparent',
                  background: isActive
                    ? 'rgba(22,163,74,0.07)'
                    : isHovered ? 'var(--raised)' : 'transparent',
                  boxShadow: isActive ? '0 1px 6px rgba(22,163,74,0.10)' : 'none',
                  transition: 'background 0.1s, box-shadow 0.15s',
                }}
              >
                {/* Title row */}
                <div style={{ display: 'flex', alignItems: 'center', gap: 5, minWidth: 0 }}>
                  {thread.status === 'busy' && (
                    <SpinnerIcon width={12} height={12} style={{ flexShrink: 0, color: 'var(--accent2)' }} />
                  )}
                  {isEditing ? (
                    <input
                      ref={inputRef}
                      value={editingTitle}
                      onChange={e => setEditingTitle(e.target.value)}
                      onBlur={commitEdit}
                      onKeyDown={e => { if (e.key === 'Enter') commitEdit(); if (e.key === 'Escape') setEditingId(null); }}
                      onClick={e => e.stopPropagation()}
                      style={{ flex: 1, fontSize: 13, fontWeight: 500, background: 'var(--bg)', border: '1px solid var(--accent)', borderRadius: 4, padding: '1px 5px', color: 'var(--text)', outline: 'none' }}
                      autoFocus
                    />
                  ) : (
                    <span
                      onDoubleClick={e => { e.stopPropagation(); startEdit(thread); }}
                      style={{ flex: 1, fontSize: 13, fontWeight: 500, color: 'var(--text)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}
                    >
                      {thread.title || 'Untitled'}
                    </span>
                  )}
                </div>

                {/* Meta row */}
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, marginTop: 3 }}>
                  <span style={{ display: 'flex', alignItems: 'center', gap: 3, fontSize: 10, color: 'var(--accent2)', fontWeight: 600 }}>
                    <FilmIcon />
                    {scopeLabel}
                  </span>
                  <span style={{ fontSize: 10, color: 'var(--dim)' }}>{fmtAgo(thread.updated_at)}</span>
                  {(thread.message_count ?? 0) > 0 && (
                    <span style={{ fontSize: 10, color: 'var(--dim)', marginLeft: 'auto' }}>
                      {thread.message_count} msg
                    </span>
                  )}
                </div>

                {/* Action buttons (hover/active) */}
                {(isHovered || isActive) && !isEditing && (
                  <div
                    onClick={e => e.stopPropagation()}
                    style={{ position: 'absolute', top: 6, right: 6, display: 'flex', gap: 2 }}
                  >
                    <button
                      type="button"
                      title="Rename"
                      onClick={e => { e.stopPropagation(); startEdit(thread); }}
                      style={{ padding: 4, background: 'var(--raised)', border: '1px solid var(--border)', borderRadius: 4, cursor: 'pointer', color: 'var(--muted)', display: 'flex', alignItems: 'center' }}
                    >
                      <PencilIcon />
                    </button>
                    <button
                      type="button"
                      title="Delete"
                      onClick={e => { e.stopPropagation(); onDeleteThread(thread.id); }}
                      style={{ padding: 4, background: 'var(--raised)', border: '1px solid var(--border)', borderRadius: 4, cursor: 'pointer', color: '#dc2626', display: 'flex', alignItems: 'center' }}
                    >
                      <TrashIcon />
                    </button>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </aside>
  );
}
