"""Publish a Trackio snapshot and its 3D media to a private static Space."""

import argparse
import fcntl
import hashlib
import json
import shutil
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import trackio
from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.utils import disable_progress_bars
from trackio.frontend_config import resolve_frontend_dir
from trackio.sqlite_storage import SQLiteStorage
from trackio.utils import canonical_project_name


def _bundle_frontend_scripts(entry, code):
    # The private Space must be able to render a 3D preview without fetching
    # more JavaScript module chunks after the dashboard has loaded.
    preload = b"TG=function(t,n,r){"
    if code.count(preload) != 1:
        raise ValueError("The installed Trackio frontend changed its module preload helper")
    code = code.replace(preload, preload + b'n=n?.filter(path=>path.endsWith(".css"));')
    with TemporaryDirectory(prefix="drivetasklab-trackio-frontend-") as temporary:
        assets = Path(temporary) / "assets"
        shutil.copytree(entry.parent, assets)
        (assets / entry.name).write_bytes(code)
        output = Path(temporary) / "trackio.js"
        subprocess.run(
            [
                "npm",
                "exec",
                "--yes",
                "--package=esbuild@0.25.12",
                "--",
                "esbuild",
                str(assets / entry.name),
                "--bundle",
                "--minify",
                "--format=esm",
                "--platform=browser",
                "--target=es2022",
                f"--outfile={output}",
            ],
            cwd=temporary,
            check=True,
            timeout=120,
        )
        return output.read_bytes()


def _frontend(project):
    frontend = resolve_frontend_dir(None, announce=False).path
    entry = next((frontend / "assets").glob("index-*.js"))
    original = b"function xs(e){return Fn.bucket_id?"
    code = entry.read_bytes()
    if code.count(original) != 1:
        raise ValueError("The installed Trackio frontend changed its static data URL helper")
    # Keep both the Parquet and GLB requests on the private Space's origin.
    code = code.replace(
        original,
        b"function xs(e){if(Fn.data_base)return new URL(e,location.origin+Fn.data_base).href;return Fn.bucket_id?",
    )
    config = dict(mode="static", project=project, private=True, version=trackio.__version__, data_base="/snapshot/")
    files = {"config.json": (json.dumps(config) + "\n").encode()}
    for file in frontend.rglob("*"):
        if file.is_file():
            files[file.relative_to(frontend).as_posix()] = code if file == entry else file
    bundle = _bundle_frontend_scripts(entry, code)
    digest = hashlib.sha256(bundle).hexdigest()[:12]
    bundle_path = f"assets/panobench-trackio-{digest}.js"
    files[bundle_path] = bundle
    index = (frontend / "index.html").read_bytes()
    script_path = f"/assets/{entry.name}".encode()
    if index.count(script_path) != 1:
        raise ValueError("The installed Trackio index changed its script reference")
    files["index.html"] = index.replace(script_path, f"/{bundle_path}".encode())
    logo_dir = Path(trackio.__file__).parent / "assets"
    for file in logo_dir.glob("trackio_logo*.png"):
        files[f"static/trackio/{file.name}"] = file
    return files


def _snapshot(store, project, database):
    source = store / SQLiteStorage.get_project_db_filename(project)
    media_root = store / "media"
    project_root = media_root / canonical_project_name(project)
    with (
        closing(sqlite3.connect(f"{source.as_uri()}?mode=ro", uri=True, timeout=30)) as local,
        closing(sqlite3.connect(database)) as copy,
    ):
        local.backup(copy)
        last_row = copy.execute("SELECT id, log_id FROM metrics ORDER BY id DESC LIMIT 1").fetchone()
        copy.execute("UPDATE configs SET config = json_remove(CAST(config AS TEXT), '$._Command')")
        copy.commit()
        media = {}
        allowed_media = {
            "trackio.object3d": {".glb"},
            "trackio.image": {".png", ".jpg", ".jpeg", ".webp"},
        }
        for (row,) in copy.execute(
            "SELECT metrics FROM metrics WHERE instr(metrics, 'trackio.object3d') > 0 OR instr(metrics, 'trackio.image') > 0"
        ):
            for preview in json.loads(row).values():
                if not isinstance(preview, dict) or preview.get("_type") not in allowed_media:
                    continue
                relative = Path(preview["file_path"])
                path = (media_root / relative).resolve(strict=True)
                if (
                    relative.is_absolute()
                    or ".." in relative.parts
                    or path.suffix.lower() not in allowed_media[preview["_type"]]
                ):
                    raise ValueError(f"Invalid media path in Trackio: {relative}")
                media[f"snapshot/media/{path.relative_to(project_root).as_posix()}"] = path
    if last_row is None:
        raise ValueError(f"Trackio project {project} has no metrics")
    return list(last_row), media


def _sync(args):
    SQLiteStorage.validate_project_name(args.project)
    state_path = args.state.resolve()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    destination = dict(project=args.project, space_id=args.space_id)
    with (
        state_path.with_suffix(".lock").open("a") as lock,
        TemporaryDirectory(prefix="drivetasklab-trackio-") as temporary,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        if state and state["destination"] != destination:
            raise ValueError("The sync state belongs to a different destination")
        root = Path(temporary)
        database = root / "snapshot.db"
        position, media = _snapshot(args.store.resolve(), args.project, database)
        if position == state.get("position") and not args.refresh_frontend:
            return

        disable_progress_bars()
        api = HfApi(endpoint="https://huggingface.co", token=True)
        space = api.space_info(args.space_id)
        if space.private is not True or space.sdk != "static":
            raise ValueError("The destination must be a private static Hugging Face Space")

        export = root / "export"
        SQLiteStorage.export_for_static_space(args.project, export, db_path_override=database)
        files = _frontend(args.project) if args.refresh_frontend or not state else {}
        files.update(
            {f"snapshot/{file.relative_to(export).as_posix()}": file for file in export.rglob("*") if file.is_file()}
        )
        previous_media = set(state.get("media", ()))
        changed_media = {name: path for name, path in media.items() if name not in previous_media}
        files.update(changed_media)
        commit = api.create_commit(
            args.space_id,
            repo_type="space",
            parent_commit=space.sha,
            commit_message=f"Sync Trackio through metric row {position[0]}",
            operations=[CommitOperationAdd(name, path) for name, path in files.items()],
        )
        state = dict(
            destination=destination, position=position, media=sorted(previous_media.union(media)), commit=commit.oid
        )
        next_state = state_path.with_suffix(".tmp")
        next_state.write_text(json.dumps(state) + "\n", encoding="utf-8")
        next_state.replace(state_path)
        print(f"Synced through metric row {position[0]} with {len(changed_media)} new 3D previews", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--space-id", required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--refresh-frontend", action="store_true", help="Rebuild and upload the dashboard frontend")
    _sync(parser.parse_args())


if __name__ == "__main__":
    main()
