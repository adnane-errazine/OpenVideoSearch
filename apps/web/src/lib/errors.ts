/**
 * Error handling utilities for API responses.
 */

export interface ErrorDetail {
  error: string;        // User-friendly message
  error_type: string;   // Error classification (e.g., 'StorageError')
  details?: string;     // Technical details — only present when LOG_DEBUG is enabled server-side
}

export interface APIErrorResponse {
  detail: ErrorDetail;
}

export class APIError extends Error {
  constructor(
    public detail: ErrorDetail,
    public status: number,
  ) {
    super(detail.error);
    this.name = 'APIError';
  }
}

/**
 * Check if a response body is an error response.
 */
export function isErrorResponse(data: unknown): data is APIErrorResponse {
  return (
    typeof data === 'object' &&
    data !== null &&
    'detail' in data &&
    typeof (data as Record<string, unknown>).detail === 'object' &&
    (data as Record<string, unknown>).detail !== null &&
    'error' in ((data as Record<string, unknown>).detail as Record<string, unknown>) &&
    'error_type' in ((data as Record<string, unknown>).detail as Record<string, unknown>)
  );
}

/**
 * Format error for display: returns {title, message}.
 */
export function formatError(err: ErrorDetail): { title: string; message: string } {
  return {
    title: `${err.error_type}`,
    message: err.details ? `${err.error}\n\n${err.details}` : err.error,
  };
}

/**
 * Format error for compact display (one line).
 */
export function formatErrorCompact(err: ErrorDetail): string {
  return err.details ? `${err.error}: ${err.details}` : err.error;
}
