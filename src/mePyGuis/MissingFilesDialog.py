import os
from typing import Dict, List, Optional

from PySide6 import QtWidgets


class MissingFilesDialog(QtWidgets.QDialog):
    """Dialog that lets the user relocate files that could not be found.

    The dialog stays open until every file has been resolved or the user cancels.
    Files can be specified one by one or looked up (non-recursively) in a folder.

    Attributes:
        resolved: Mapping of the originally missing path to its new location.
    """

    def __init__(self, missingFiles: List[str], parent: Optional[QtWidgets.QWidget] = None, startDir: str = "", title: str = "MetExtract - Missing files") -> None:
        """Creates the dialog.

        Args:
            missingFiles (List[str]): Paths that could not be found.
            parent (Optional[QtWidgets.QWidget]): Parent widget.
            startDir (str): Initial directory of the file/folder selection dialogs.
            title (str): Window title.
        """
        super().__init__(parent)
        self.setModal(True)
        self.setWindowTitle(title)
        self.setMinimumSize(700, 400)

        self.resolved: Dict[str, str] = {}
        self._lastDir = startDir
        self._missing: List[str] = list(missingFiles)

        layout = QtWidgets.QVBoxLayout(self)

        self.infoLabel = QtWidgets.QLabel()
        self.infoLabel.setWordWrap(True)
        layout.addWidget(self.infoLabel)

        self.fileList = QtWidgets.QListWidget()
        self.fileList.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.fileList.itemDoubleClicked.connect(lambda _item: self._specifyFile())
        layout.addWidget(self.fileList)

        self.statusLabel = QtWidgets.QLabel()
        self.statusLabel.setWordWrap(True)
        layout.addWidget(self.statusLabel)

        buttons = QtWidgets.QHBoxLayout()
        self.specifyBut = QtWidgets.QPushButton("Specify selected file...")
        self.specifyBut.setToolTip("Select the location of the file that is highlighted in the list")
        self.specifyBut.clicked.connect(self._specifyFile)
        buttons.addWidget(self.specifyBut)

        self.folderBut = QtWidgets.QPushButton("Search in folder...")
        self.folderBut.setToolTip("Look for all missing files in a folder (subfolders are not searched)")
        self.folderBut.clicked.connect(self._searchInFolder)
        buttons.addWidget(self.folderBut)

        buttons.addStretch(1)

        self.cancelBut = QtWidgets.QPushButton("Cancel")
        self.cancelBut.clicked.connect(self.reject)
        buttons.addWidget(self.cancelBut)
        layout.addLayout(buttons)

        self._refresh()

    def _refresh(self) -> None:
        """Updates the list of missing files and closes the dialog once none are left."""
        if len(self._missing) == 0:
            self.accept()
            return

        self.infoLabel.setText(f"{len(self._missing)} file(s) could not be found at the specified location. Specify each file directly or search for them in a folder. Cancel to abort loading.")
        self.fileList.clear()
        for f in self._missing:
            self.fileList.addItem(f)
        self.fileList.setCurrentRow(0)

    def _specifyFile(self) -> None:
        """Asks the user for the location of the selected missing file."""
        item = self.fileList.currentItem()
        if item is None:
            self.statusLabel.setText("Select a file from the list first.")
            return

        missing = item.text()
        newFile, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            f"Specify location of {os.path.basename(missing)}",
            self._lastDir,
            "All files (*.*)",
        )
        if not newFile:
            return

        newFile = newFile.replace("\\", "/")
        self._lastDir = os.path.dirname(newFile)
        self.resolved[missing] = newFile
        self._missing.remove(missing)
        self.statusLabel.setText(f"Specified: {newFile}")
        self._refresh()

    def _searchInFolder(self) -> None:
        """Looks for the missing files by name in a folder chosen by the user (no recursion)."""
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Select folder containing the missing files", self._lastDir)
        if not folder:
            return

        self._lastDir = folder
        found = 0
        for missing in list(self._missing):
            candidate = os.path.join(folder, os.path.basename(missing.replace("\\", "/"))).replace("\\", "/")
            if os.path.isfile(candidate):
                self.resolved[missing] = candidate
                self._missing.remove(missing)
                found += 1

        self.statusLabel.setText(f"Found {found} file(s) in {folder}")
        self._refresh()


def resolveMissingFiles(missingFiles: List[str], parent: Optional[QtWidgets.QWidget] = None, startDir: str = "") -> Optional[Dict[str, str]]:
    """Shows the missing-files dialog until all files are resolved or the user cancels.

    Args:
        missingFiles (List[str]): Paths that could not be found.
        parent (Optional[QtWidgets.QWidget]): Parent widget.
        startDir (str): Initial directory of the selection dialogs.

    Returns:
        Optional[Dict[str, str]]: Mapping of missing path to new path, or None if the user cancelled.
    """
    dlg = MissingFilesDialog(missingFiles, parent=parent, startDir=startDir)
    if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted:
        return dlg.resolved
    return None
