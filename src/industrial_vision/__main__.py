"""Allow ``python -m industrial_vision`` (deprecated; use ``python -m ingrav``)."""

from ingrav.apps.cli.main import main

raise SystemExit(main())
