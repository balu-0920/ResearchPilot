from bson import ObjectId
from bson.errors import InvalidId

from app.core.exceptions import NotFoundError


def parse_object_id(value: str, what: str = "Resource") -> ObjectId:
    """Parse a string id; malformed ids are reported as not found."""
    try:
        return ObjectId(value)
    except (InvalidId, TypeError):
        raise NotFoundError(f"{what} not found") from None
