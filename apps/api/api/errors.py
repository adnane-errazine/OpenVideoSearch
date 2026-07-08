"""Application error types."""


class AppError(Exception):
    """Base class for all application errors.

    Attributes:
        error_type: Classification of the error (e.g., 'StorageError', 'DatabaseError')
        user_message: User-friendly description
        technical_details: Root cause / debugging info
    """

    def __init__(self, error_type: str, user_message: str, technical_details: str):
        self.error_type = error_type
        self.user_message = user_message
        self.technical_details = technical_details
        super().__init__(f"{error_type}: {technical_details}")


# ── Service/Infrastructure errors ──


class ServiceError(AppError):
    """Underlying service (DB, storage) failure."""

    pass


class DatabaseError(ServiceError):
    """Database query or connection failed."""

    def __init__(self, technical_details: str):
        super().__init__(
            error_type="DatabaseError",
            user_message="Database unavailable",
            technical_details=technical_details,
        )


class StorageError(ServiceError):
    """Object storage backend operations failed."""

    def __init__(self, technical_details: str):
        super().__init__(
            error_type="StorageError",
            user_message="Storage backend unavailable",
            technical_details=technical_details,
        )


# ── Validation errors ──


class ValidationError(AppError):
    """Invalid user input or request data."""

    def __init__(self, user_message: str, technical_details: str = ""):
        super().__init__(
            error_type="ValidationError",
            user_message=user_message,
            technical_details=technical_details or user_message,
        )


# ── Business logic errors ──


class BusinessLogicError(AppError):
    """Operation violates business rules."""

    pass


class ResourceNotFoundError(BusinessLogicError):
    """Resource does not exist or is not accessible by the caller."""

    def __init__(self, resource_id: str, resource_type: str = "Resource"):
        super().__init__(
            error_type="ResourceNotFoundError",
            user_message=f"{resource_type} not found",
            technical_details=f"{resource_type} {resource_id} does not exist.",
        )


class MediaNotReadyError(BusinessLogicError):
    """Media item is still processing; the requested operation is not allowed yet."""

    def __init__(self, media_id: str, current_status: str):
        super().__init__(
            error_type="MediaNotReadyError",
            user_message="Cannot perform this operation while the media is processing",
            technical_details=(
                f"Media {media_id} is in '{current_status}' state. Wait for processing to complete."
            ),
        )
