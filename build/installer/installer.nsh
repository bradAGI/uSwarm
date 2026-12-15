; Additions to electron-builder's assisted NSIS installer (nsis.include in package.json).
; The uninstaller's welcome page says that the node's data stays behind. Pages are not shown
; in a silent uninstall, so an update, which runs the old uninstaller silently, is not held up.
!macro customUnWelcomePage
  !define MUI_WELCOMEPAGE_TITLE "Uninstall µSwarm"
  !define MUI_WELCOMEPAGE_TEXT "This removes the µSwarm app from this computer.$\r$\n$\r$\nYour node's data is kept: its identity key, settings, credit ledger, receipts and chats stay in your user folder, under %APPDATA%\uswarm (or %APPDATA%\sidecar after an upgrade from an earlier version). Installing µSwarm again picks them up where you left off. To remove them, delete that folder yourself after uninstalling.$\r$\n$\r$\nClick Next to continue."
  !insertmacro MUI_UNPAGE_WELCOME
!macroend
