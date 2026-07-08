import { isProcessing, STAGE_LABELS } from './helpers';

export function StatusDot({ status, error }: { status: string; error?: string | null }) {
  const color =
    status === 'ready'
      ? '#16a34a'
      : status === 'failed'
        ? '#dc2626'
        : isProcessing(status)
          ? '#d97706'
          : '#9ca3af';
  const label =
    status === 'ready'
      ? 'Ready'
      : status === 'failed'
        ? 'Failed'
        : isProcessing(status)
          ? (STAGE_LABELS[status] ?? 'Processing')
          : status;
  return (
    <span
      title={status === 'failed' && error ? error : undefined}
      style={{ display: 'flex', alignItems: 'center', gap: 5, fontSize: 11, color }}
    >
      <span
        style={{
          width: 6,
          height: 6,
          borderRadius: 3,
          background: color,
          flexShrink: 0,
          display: 'inline-block',
        }}
      />
      {label}
    </span>
  );
}
