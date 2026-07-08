import type { ComponentProps } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';

type CodeProps = ComponentProps<'code'>;

function urlTransform(url: string): string {
  // Allow seek:// for our timestamp handler; block javascript: and other
  // dangerous protocols; pass everything else through (react-markdown v10
  // strips non-http(s) by default which would break our seek links).
  if (/^javascript:/i.test(url) || /^vbscript:/i.test(url) || /^data:/i.test(url)) return '';
  return url;
}

export function MarkdownRenderer({ content, onSeekVideo }: { content: string; onSeekVideo?: (videoId: string, sec: number) => void }) {
  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm]}
      urlTransform={urlTransform}
      components={{
        strong: ({ children }) => <strong style={{ fontWeight: 700 }}>{children}</strong>,
        em: ({ children }) => <em style={{ fontStyle: 'italic' }}>{children}</em>,
        // react-markdown v10 dropped the `inline` prop. Fenced/block code carries a
        // `language-*` className (and is wrapped by <pre>); inline code has neither.
        // Detect via className so inline code never renders a block <pre> inside a <p>.
        code: ({ className, children }: CodeProps) => {
          const isBlock = /\blanguage-/.test(className ?? '');
          return isBlock ? (
            <code
              className={className}
              style={{ fontFamily: 'JetBrains Mono, monospace', fontSize: '0.9em' }}
            >
              {children}
            </code>
          ) : (
            <code
              style={{
                background: 'var(--raised)',
                border: '1px solid var(--border)',
                borderRadius: 3,
                padding: '1px 5px',
                fontFamily: 'JetBrains Mono, monospace',
                fontSize: '0.9em',
                color: 'var(--accent)',
              }}
            >
              {children}
            </code>
          );
        },
        // Block wrapper for fenced code (the <code> above stays unstyled-as-block here).
        pre: ({ children }) => (
          <pre
            style={{
              background: 'var(--raised)',
              border: '1px solid var(--border)',
              borderRadius: 6,
              padding: '10px',
              overflow: 'auto',
              fontFamily: 'JetBrains Mono, monospace',
              fontSize: '0.9em',
              margin: '6px 0',
            }}
          >
            {children}
          </pre>
        ),
        p: ({ children }) => <p style={{ margin: '0 0 8px', lineHeight: 1.65 }}>{children}</p>,
        h1: ({ children }) => <h1 style={{ fontSize: 16, fontWeight: 700, margin: '12px 0 6px', color: 'var(--text)', letterSpacing: '-0.01em' }}>{children}</h1>,
        h2: ({ children }) => <h2 style={{ fontSize: 14, fontWeight: 700, margin: '10px 0 5px', color: 'var(--text)', letterSpacing: '-0.01em' }}>{children}</h2>,
        h3: ({ children }) => <h3 style={{ fontSize: 13, fontWeight: 700, margin: '8px 0 4px', color: 'var(--muted)' }}>{children}</h3>,
        a: ({ href, children }) => {
          // Render image links inline rather than as hyperlinks.
          // Presigned S3 URLs for frames end with .jpg or contain common image patterns.
          if (href && /\.(jpg|jpeg|png|gif|webp)(\?|$)/i.test(href)) {
            return (
              <span style={{ display: 'block', margin: '6px 0' }}>
                <img
                  src={href}
                  alt={typeof children === 'string' ? children : 'image'}
                  style={{ maxWidth: '100%', maxHeight: 320, borderRadius: 6, objectFit: 'contain', cursor: 'pointer' }}
                  onClick={() => window.open(href, '_blank')}
                />
              </span>
            );
          }
          if (href?.startsWith('seek://') && onSeekVideo) {
            const [videoId, secStr] = href.slice(7).split('/');
            const sec = parseFloat(secStr);
            if (videoId && !isNaN(sec)) {
              return (
                <button
                  type="button"
                  onClick={() => onSeekVideo(videoId, sec)}
                  style={{
                    display: 'inline-flex', alignItems: 'center', gap: 3,
                    background: 'rgba(22,163,74,0.10)', border: '1px solid rgba(22,163,74,0.22)',
                    borderRadius: 5, padding: '1px 6px 1px 4px',
                    fontFamily: 'JetBrains Mono, monospace', fontSize: '0.82em', fontWeight: 600,
                    color: 'var(--accent2)', cursor: 'pointer',
                    transition: 'background 0.12s, transform 0.12s',
                    verticalAlign: 'middle', lineHeight: 1.6,
                  }}
                  onMouseEnter={e => { e.currentTarget.style.background = 'rgba(22,163,74,0.18)'; e.currentTarget.style.transform = 'translateY(-1px)'; }}
                  onMouseLeave={e => { e.currentTarget.style.background = 'rgba(22,163,74,0.10)'; e.currentTarget.style.transform = 'none'; }}
                >
                  <span style={{ fontSize: '0.85em', lineHeight: 1 }}>▶</span>
                  {children}
                </button>
              );
            }
          }
          return (
            <a href={href} target="_blank" rel="noopener noreferrer" style={{ color: 'var(--accent)', textDecoration: 'underline', cursor: 'pointer' }}>
              {children}
            </a>
          );
        },
        ul: ({ children }) => (
          <ul style={{ margin: '4px 0 8px', paddingLeft: 20, color: 'var(--text)' }}>{children}</ul>
        ),
        ol: ({ children }) => (
          <ol style={{ margin: '4px 0 8px', paddingLeft: 20, color: 'var(--text)' }}>{children}</ol>
        ),
        li: ({ children }) => <li style={{ marginBottom: 4, lineHeight: 1.55 }}>{children}</li>,
        blockquote: ({ children }) => (
          <blockquote
            style={{
              borderLeft: '3px solid var(--accent2)',
              paddingLeft: 12,
              marginLeft: 0,
              margin: '6px 0',
              color: 'var(--muted)',
              fontStyle: 'italic',
              background: 'rgba(22,163,74,0.04)',
              borderRadius: '0 4px 4px 0',
              padding: '4px 4px 4px 12px',
            }}
          >
            {children}
          </blockquote>
        ),
      }}
    >
      {content}
    </ReactMarkdown>
  );
}

