import type { AgentAsset, AgentThread, MediaItem } from '@/lib/types';

export type BudgetSnapshot = {
  usable_input_budget?: number;
  token_count_estimate?: number;
  image_token_estimate?: number;
  messages_omitted?: number;
  budget_pct?: number;
  budget_tier?: string;
  sections_breakdown?: Record<string, number>;
  actual_input_tokens?: number;
};

export type RuntimeLog = {
  id: string;
  event_type: string;
  payload: Record<string, unknown>;
};

export const SECTION_META: { key: string; label: string; color: string }[] = [
  { key: 'system_overhead', label: 'System', color: '#6366F1' },
  { key: 'videos_in_scope', label: 'Media in Scope', color: '#16A34A' },
  { key: 'thread_summary', label: 'Thread Summary', color: '#EA580C' },
  { key: 'message_history', label: 'Message History', color: '#7C3AED' },
  { key: 'available_assets_manifest', label: 'Assets Manifest', color: '#059669' },
  { key: 'current_input', label: 'Current Input', color: '#2563EB' },
  { key: 'image_tokens', label: 'Images', color: '#DB2777' },
];

export const TIER_COLOR: Record<string, string> = {
  HEALTHY: '#059669',
  MODERATE: '#EA580C',
  HIGH: '#DC2626',
};

export function RuntimePanel({
  thread,
  scopedVideos,
  assets,
  attachedAssetIds,
  budgetSnapshot,
  runtimeLog,
  onToggleAsset,
}: {
  thread: AgentThread | null;
  scopedVideos: MediaItem[];
  assets: AgentAsset[];
  attachedAssetIds: string[];
  budgetSnapshot: BudgetSnapshot | null;
  runtimeLog: RuntimeLog[];
  onToggleAsset: (assetId: string) => void;
}) {
  return (
    <>
      <section className="runtime-section">
        <div className="label">Scope</div>
        <div className="scope-list">
          {scopedVideos.map(media => (
            <div key={media.id} className="scope-video">
              <span>{media.title}</span>
              <small>{media.kind} · {media.status}</small>
            </div>
          ))}
          {scopedVideos.length === 0 && (
            <div className="scope-empty">No media in scope.</div>
          )}
        </div>
      </section>

      <ContextWindowSection snapshot={budgetSnapshot} thread={thread} />

      <section className="runtime-section">
        <div className="label">Assets</div>
        <div className="asset-list">
          {assets.map(asset => (
            <button
              key={asset.id}
              type="button"
              className={`asset-item ${attachedAssetIds.includes(asset.id) ? 'active' : ''}`}
              onClick={() => onToggleAsset(asset.id)}
            >
              <span>{asset.title || asset.id.slice(0, 8)}</span>
              <small>{asset.kind}</small>
            </button>
          ))}
          {assets.length === 0 && <div className="scope-empty">No conversation assets.</div>}
        </div>
      </section>

      <section className="runtime-section">
        <div className="label">Runtime</div>
        <div className="runtime-log">
          {runtimeLog.map(item => (
            <div key={item.id} className="runtime-event">
              <span>{item.event_type}</span>
              <small>{summarizePayload(item.payload)}</small>
            </div>
          ))}
          {runtimeLog.length === 0 && <div className="scope-empty">No active run events.</div>}
        </div>
      </section>
    </>
  );
}

function ContextWindowSection({
  snapshot,
  thread,
}: {
  snapshot: BudgetSnapshot | null;
  thread: AgentThread | null;
}) {
  const usableBudget = snapshot?.usable_input_budget ?? 0;
  const userTokens = snapshot?.token_count_estimate ?? 0;
  const pct = snapshot?.budget_pct ?? 0;
  const tier = snapshot?.budget_tier ?? '';
  const breakdown = snapshot?.sections_breakdown ?? {};
  const systemOverhead = (breakdown['system_overhead'] as number) ?? 0;
  const omittedCount = breakdown['messages_omitted'] ?? 0;
  const actualInputTokens = snapshot?.actual_input_tokens;

  // Show full context cost (system + user content) against the full safe window.
  const totalUsed = systemOverhead + userTokens;
  const totalWindow = systemOverhead + usableBudget;

  const sections = SECTION_META
    .map(m => ({ ...m, tokens: (breakdown[m.key] as number) ?? 0 }))
    .filter(s => s.tokens > 0);

  const tierColor = TIER_COLOR[tier] ?? 'var(--accent)';

  return (
    <section className="runtime-section">
      <div className="label">Context Window</div>
      {snapshot ? (
        <>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginTop: 8 }}>
            <span style={{ fontSize: 13, fontWeight: 700 }}>
              {totalUsed.toLocaleString()}
              <span style={{ color: 'var(--muted)', fontWeight: 400 }}> / {totalWindow.toLocaleString()}</span>
            </span>
            {tier && (
              <span style={{ fontSize: 10, fontWeight: 700, color: tierColor, letterSpacing: '0.04em' }}>
                {tier} · {pct}%
              </span>
            )}
          </div>
          <div className="ctx-bar">
            {totalWindow > 0 && sections.map(s => (
              <div
                key={s.key}
                style={{
                  width: `${Math.max(0.4, (s.tokens / totalWindow) * 100)}%`,
                  background: s.color,
                }}
                title={`${s.label}: ${s.tokens.toLocaleString()} tokens`}
              />
            ))}
          </div>
          <div>
            {sections.map(s => (
              <div key={s.key} className="ctx-row">
                <div className="ctx-dot" style={{ background: s.color }} />
                <span style={{ flex: 1, fontSize: 11, color: 'var(--muted)' }}>{s.label}</span>
                <strong style={{ fontSize: 11 }}>{s.tokens.toLocaleString()}</strong>
              </div>
            ))}
          </div>
          {omittedCount > 0 && (
            <div style={{ marginTop: 6, fontSize: 10, color: 'var(--muted)' }}>
              {omittedCount} older message{omittedCount !== 1 ? 's' : ''} omitted · see thread summary
            </div>
          )}
          {actualInputTokens != null && (
            <div style={{ marginTop: 6, display: 'flex', justifyContent: 'space-between', fontSize: 10 }}>
              <span style={{ color: 'var(--dim)' }}>Actual last call</span>
              <span style={{ fontWeight: 700 }}>{actualInputTokens.toLocaleString()} tokens</span>
            </div>
          )}
        </>
      ) : (
        <div style={{ fontSize: 11, color: 'var(--muted)', marginTop: 8 }}>No run data yet.</div>
      )}
      {thread && (
        <>
          <div style={{ marginTop: 10, marginBottom: 2, fontSize: 10, fontWeight: 700, color: 'var(--dim)', textTransform: 'uppercase', letterSpacing: '0.06em' }}>
            Thread totals
          </div>
          <Metric label="Input tokens" value={thread.total_input_tokens} />
          <Metric label="Output tokens" value={thread.total_output_tokens} />
        </>
      )}
    </section>
  );
}

function Metric({ label, value }: { label: string; value: number }) {
  return (
    <div className="metric">
      <span>{label}</span>
      <strong>{value.toLocaleString()}</strong>
    </div>
  );
}

function summarizePayload(payload: Record<string, unknown>) {
  if (typeof payload.status === 'string') return payload.status;
  if (typeof payload.agent_role === 'string') return payload.agent_role;
  if (Array.isArray(payload.asset_ids)) return `${payload.asset_ids.length} assets`;
  if (typeof payload.reason === 'string') return payload.reason;
  if (typeof payload.error === 'string') return payload.error;
  return '';
}
