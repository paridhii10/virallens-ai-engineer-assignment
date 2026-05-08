from __future__ import annotations

import sys
import site


def ensure_user_site_packages() -> None:
    """Ensure `pip --user` packages are importable in constrained shells."""
    try:
        user_site = site.getusersitepackages()
    except Exception:
        return
    if user_site and user_site not in sys.path:
        sys.path.append(user_site)
