# Copyright 2026 Chris Lindeman
# SPDX-License-Identifier: Apache-2.0

"""Record viewer: HTML rendering (render), the localhost server (server, imported lazily),
and the pages for another application to serve (respond, wsgi_app)."""

from langtrail.viewer.app import Response, respond, wsgi_app

__all__ = ["Response", "respond", "wsgi_app"]
