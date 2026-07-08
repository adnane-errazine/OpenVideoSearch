import { ErrorDetail } from '@/lib/errors';

export function ErrorBanner({ error }: { error: ErrorDetail }) {
  return (
    <div
      style={{
        background: 'rgba(220, 38, 38, 0.08)',
        border: '1px solid rgba(220, 38, 38, 0.2)',
        borderRadius: 8,
        padding: 16,
        color: '#dc2626',
        fontFamily: 'Plus Jakarta Sans, sans-serif',
        fontSize: 13,
      }}
    >
      <div style={{ fontWeight: 600, marginBottom: 6 }}>⚠️ {error.error}</div>
      <div style={{ fontSize: 12, opacity: 0.85, whiteSpace: 'pre-wrap', wordBreak: 'break-word' }}>
        {error.details}
      </div>
    </div>
  );
}

export function ErrorBannerInline({ error }: { error: ErrorDetail }) {
  return (
    <div
      style={{
        padding: 16,
        textAlign: 'center',
        color: 'var(--muted)',
      }}
    >
      <div style={{ fontSize: 14, fontWeight: 600, marginBottom: 6, color: '#dc2626' }}>
        ⚠️ {error.error}
      </div>
      <div style={{ fontSize: 12, whiteSpace: 'pre-wrap', wordBreak: 'break-word' }}>
        {error.details}
      </div>
    </div>
  );
}
