"""Static registry of the OAuth providers NOVA can connect to.

Each :class:`OAuthProvider` describes everything needed to sign in to a
service and to identify the account that granted access.

NOVA signs in as a *public* client, so what ships here is at most a client
**identifier** -- the ``DEFAULT_*_CLIENT_ID`` constants below.  An identifier
is not a secret: it travels in every authorisation URL and proves nothing on
its own.  What protects the flow is PKCE (Google, Microsoft) or the device
flow (GitHub), neither of which needs a client secret.  No secret is ever
stored in this file, in the repository or in a build.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List

# Public base URL used to build OAuth redirect URIs.  Must match exactly what
# is registered in each provider's console.  The default targets the Vite dev
# server, which proxies /api to the API so the OAuth popup shares an origin
# with the UI; deployments override it with their real domain.
DEFAULT_PUBLIC_URL = "http://localhost:5173"

# ── Built-in public client identifiers ───────────────────────
# The applications NOVA is registered as with each provider, so a fresh
# install can sign in without anyone visiting a developer console.  They are
# deliberately empty until the applications are registered; until then a
# provider without user-supplied credentials reports ``setup_required``.
# Each one can be overridden at run time through the matching ``NOVA_*``
# environment variable (see ``.env.example``).
#
# Only identifiers belong here.  Never add a client secret to this file.
DEFAULT_GOOGLE_CLIENT_ID = ""
DEFAULT_MICROSOFT_CLIENT_ID = ""
DEFAULT_GITHUB_CLIENT_ID = ""

#: Scopes asked for in the GitHub device flow.  An OAuth App honours them; a
#: GitHub App ignores them and uses its configured permissions instead.
GITHUB_DEVICE_SCOPES = ("repo", "read:user", "user:email")


def get_public_url() -> str:
    """Return the public base URL of the API (no trailing slash)."""
    return os.getenv("NOVA_PUBLIC_URL", DEFAULT_PUBLIC_URL).rstrip("/")


@dataclass(frozen=True)
class OAuthProvider:
    """Configuration for a single OAuth 2.0 provider."""

    id: str
    label: str
    authorize_url: str
    token_url: str
    scopes: List[str]
    client_id_env: str
    client_secret_env: str
    userinfo_url: str
    #: Environment variable overriding the built-in public client id.
    public_client_id_env: str = ""
    #: Built-in public client id shipped with NOVA (empty = none registered).
    default_public_client_id: str = ""
    #: Environment variable holding an *optional* secret for the public
    #: client.  Only Google needs this: its "Desktop app" clients are issued
    #: a secret that Google documents as non-confidential.  Never required,
    #: and never given a built-in default.
    public_client_secret_env: str = ""
    #: Device authorisation endpoint (RFC 8628); empty when unsupported.
    device_code_url: str = ""
    #: Extra query params appended to the authorization request.
    extra_authorize_params: Dict[str, str] = field(default_factory=dict)
    #: Whether the provider can issue refresh tokens.
    supports_refresh: bool = True
    #: URL of the developer console where the app is registered.
    console_url: str = ""
    #: True when NOVA can register the app for the operator automatically.
    supports_auto_setup: bool = False
    #: Human-readable summary shown in the UI.
    description: str = ""

    @property
    def redirect_uri(self) -> str:
        """Redirect URI to register in the provider's developer console."""
        return f"{get_public_url()}/api/v1/connections/{self.id}/callback"

    @property
    def public_client_id(self) -> str:
        """The public client id to sign in with, or ``""`` when there is none.

        Read at call time so an override in the environment applies without
        a restart of whichever process imported this module first.
        """
        override = os.getenv(self.public_client_id_env, "") if self.public_client_id_env else ""
        return (override or self.default_public_client_id).strip()

    @property
    def public_client_secret(self) -> str:
        """Optional non-confidential secret of the public client (``""`` if none)."""
        if not self.public_client_secret_env:
            return ""
        return os.getenv(self.public_client_secret_env, "").strip()

    @property
    def scope_string(self) -> str:
        """Space-delimited scope list for the authorization request."""
        return " ".join(self.scopes)


GOOGLE = OAuthProvider(
    id="google",
    label="Google",
    authorize_url="https://accounts.google.com/o/oauth2/v2/auth",
    token_url="https://oauth2.googleapis.com/token",
    scopes=[
        "openid",
        "email",
        "profile",
        "https://www.googleapis.com/auth/gmail.readonly",
        "https://www.googleapis.com/auth/gmail.send",
        "https://www.googleapis.com/auth/calendar",
        "https://www.googleapis.com/auth/drive",
        "https://www.googleapis.com/auth/spreadsheets",
        "https://www.googleapis.com/auth/documents",
    ],
    client_id_env="GOOGLE_CLIENT_ID",
    client_secret_env="GOOGLE_CLIENT_SECRET",
    userinfo_url="https://openidconnect.googleapis.com/v1/userinfo",
    public_client_id_env="NOVA_GOOGLE_CLIENT_ID",
    default_public_client_id=DEFAULT_GOOGLE_CLIENT_ID,
    public_client_secret_env="NOVA_GOOGLE_CLIENT_SECRET",
    # access_type=offline + prompt=consent are required to receive a refresh
    # token; without them Google only returns one on the very first consent.
    extra_authorize_params={
        "access_type": "offline",
        "prompt": "consent",
        "include_granted_scopes": "true",
    },
    console_url="https://console.cloud.google.com/apis/credentials",
    # Google deliberately exposes no API for creating OAuth clients, so the
    # operator has to register the app by hand once.
    supports_auto_setup=False,
    description="Gmail, Calendar, Drive, Sheets and Docs",
)

MICROSOFT = OAuthProvider(
    id="microsoft",
    label="Microsoft",
    # Tenant is resolved lazily in ``build_authorize_url`` via ``{tenant}``.
    authorize_url="https://login.microsoftonline.com/{tenant}/oauth2/v2.0/authorize",
    token_url="https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token",
    scopes=[
        "offline_access",
        "openid",
        "email",
        "profile",
        "User.Read",
        "Mail.Read",
        "Mail.Send",
        "Calendars.ReadWrite",
        "Files.ReadWrite",
    ],
    client_id_env="MICROSOFT_CLIENT_ID",
    client_secret_env="MICROSOFT_CLIENT_SECRET",
    userinfo_url="https://graph.microsoft.com/v1.0/me",
    # No secret variable on purpose: a Microsoft public client that sends a
    # secret is rejected, so there is nothing to configure.
    public_client_id_env="NOVA_MICROSOFT_CLIENT_ID",
    default_public_client_id=DEFAULT_MICROSOFT_CLIENT_ID,
    console_url="https://portal.azure.com/#view/Microsoft_AAD_RegisteredApps",
    # Registration is scriptable through the Azure CLI, but not callable from
    # here without the operator's Azure credentials.
    supports_auto_setup=False,
    description="Outlook mail, Calendar and OneDrive",
)

GITHUB = OAuthProvider(
    id="github",
    label="GitHub",
    # GitHub Apps use the very same user-to-server OAuth endpoints as OAuth
    # Apps; what differs is that access comes from the app's configured
    # permissions rather than from a ``scope`` parameter.
    authorize_url="https://github.com/login/oauth/authorize",
    token_url="https://github.com/login/oauth/access_token",
    scopes=[],
    client_id_env="GITHUB_CLIENT_ID",
    client_secret_env="GITHUB_CLIENT_SECRET",
    userinfo_url="https://api.github.com/user",
    public_client_id_env="NOVA_GITHUB_CLIENT_ID",
    default_public_client_id=DEFAULT_GITHUB_CLIENT_ID,
    device_code_url="https://github.com/login/device/code",
    console_url="https://github.com/settings/apps",
    # The app-manifest flow lets NOVA register the GitHub App in one click and
    # receive the credentials back automatically.
    supports_auto_setup=True,
    description="Repositories, issues and pull requests",
)

PROVIDERS: Dict[str, OAuthProvider] = {
    GOOGLE.id: GOOGLE,
    MICROSOFT.id: MICROSOFT,
    GITHUB.id: GITHUB,
}


def get_provider(provider_id: str) -> OAuthProvider | None:
    """Return the provider config for ``provider_id`` (``None`` if unknown)."""
    return PROVIDERS.get(provider_id.lower())


def resolve_url(url: str, tenant: str = "common") -> str:
    """Substitute runtime placeholders (currently only Microsoft's tenant)."""
    return url.replace("{tenant}", tenant)
