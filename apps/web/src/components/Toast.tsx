import { CloseIcon } from './icons';

export interface ToastProps {
  id: string;
  title: string;
  message: string;
  type: 'success' | 'error' | 'warning' | 'info';
  duration?: number;
}

const colors = {
  success: { bg: 'rgba(21, 128, 61, 0.1)', border: 'rgba(21, 128, 61, 0.3)', text: '#15803d' },
  error: { bg: 'rgba(220, 38, 38, 0.1)', border: 'rgba(220, 38, 38, 0.3)', text: '#dc2626' },
  warning: { bg: 'rgba(217, 119, 6, 0.1)', border: 'rgba(217, 119, 6, 0.3)', text: '#d97706' },
  info: { bg: 'rgba(59, 130, 246, 0.1)', border: 'rgba(59, 130, 246, 0.3)', text: '#3b82f6' },
};

export function Toast({ title, message, type, onDismiss }: ToastProps & { onDismiss: () => void }) {
  const color = colors[type];
  const icon = type === 'error' ? '❌' : type === 'success' ? '✓' : type === 'warning' ? '⚠️' : 'ℹ️';

  return (
    <div
      style={{
        display: 'flex',
        gap: 10,
        padding: 12,
        borderRadius: 8,
        border: `1px solid ${color.border}`,
        background: color.bg,
        color: color.text,
        marginBottom: 8,
        maxWidth: 400,
        fontSize: 13,
        fontFamily: 'Plus Jakarta Sans, sans-serif',
      }}
    >
      <span style={{ flexShrink: 0, fontSize: 16 }}>{icon}</span>
      <div style={{ flex: 1 }}>
        <div style={{ fontWeight: 600, marginBottom: 2 }}>{title}</div>
        <div style={{ fontSize: 12, whiteSpace: 'pre-wrap', wordBreak: 'break-word', opacity: 0.9 }}>
          {message}
        </div>
      </div>
      <button
        onClick={onDismiss}
        style={{
          background: 'none',
          border: 'none',
          color: color.text,
          cursor: 'pointer',
          flexShrink: 0,
          opacity: 0.7,
        }}
      >
        <CloseIcon width={12} height={12} />
      </button>
    </div>
  );
}

export function ToastContainer({ toasts, onDismiss }: { toasts: ToastProps[]; onDismiss: (id: string) => void }) {
  return (
    <div
      style={{
        position: 'fixed',
        bottom: 20,
        right: 20,
        zIndex: 9999,
        maxWidth: 420,
      }}
    >
      {toasts.map(toast => (
        <Toast
          key={toast.id}
          {...toast}
          onDismiss={() => onDismiss(toast.id)}
        />
      ))}
    </div>
  );
}
