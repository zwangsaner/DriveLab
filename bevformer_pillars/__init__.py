"""Compatibility for snapshots and commands created before the projects/ migration."""

from projects._compat import expose_legacy_package

expose_legacy_package(__name__)
