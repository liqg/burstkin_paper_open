#!/usr/bin/env Rscript
# Install the pinned R dependency closure listed in R-packages.txt.
#
# The table is ordered topologically (InstallOrder), so every package is
# installed after the packages it depends on.  InstallOrder was derived from
# the reference container with tools::package_dependencies() restricted to
# Depends/Imports/LinkingTo; Suggests and dev/test extras are excluded.
#
# Usage: Rscript install-R-packages.R /path/to/R-packages.txt

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("usage: install-R-packages.R R-packages.txt")
table_path <- normalizePath(args[[1]], mustWork = TRUE)

pkgs <- read.delim(table_path, stringsAsFactors = FALSE, quote = "",
                   check.names = FALSE)
required <- c("Package", "Version", "Source", "URL", "Ref", "InstallOrder")
if (!all(required %in% names(pkgs))) {
  stop("R-packages.txt is missing columns: ",
       paste(setdiff(required, names(pkgs)), collapse = ", "))
}

lib <- .libPaths()[[1L]]
options(repos = c(CRAN = "https://cloud.r-project.org"),
        timeout = 600,
        install.packages.check.source = "no")
Sys.setenv(MAKEFLAGS = paste0("-j", max(1L, min(4L, parallel::detectCores()))))

github_ssh <- function(url) {
  ssh <- sub("^https://github\\.com/", "git@github.com:", url)
  if (!grepl("\\.git$", ssh)) ssh <- paste0(ssh, ".git")
  ssh
}

fetch_tarball <- function(url, dest) {
  part <- paste0(dest, ".part")
  for (attempt in seq_len(3)) {
    unlink(part)
    ok <- tryCatch({
      utils::download.file(url, part, mode = "wb", quiet = TRUE,
                           method = "libcurl")
      file.exists(part) && file.size(part) > 0
    }, error = function(e) {
      message("download attempt ", attempt, " failed: ", conditionMessage(e))
      FALSE
    })
    if (ok) {
      if (!file.rename(part, dest)) {
        file.copy(part, dest, overwrite = TRUE)
        unlink(part)
      }
      return(TRUE)
    }
    Sys.sleep(3)
  }
  FALSE
}

install_one <- function(pkg, version, source, url, ref) {
  # packageVersion() reads the DESCRIPTION without loading the namespace, so
  # replacing a loaded recommended package (Matrix) is safe.
  installed_version <- tryCatch(
    as.character(utils::packageVersion(pkg)),
    error = function(e) NA_character_
  )
  if (identical(installed_version, version)) {
    message("[skip]    ", pkg, " ", version, " (already installed)")
    return(invisible(TRUE))
  }

  # Reuse a BuildKit cache mount for downloaded tarballs when present; this
  # keeps interrupted builds cheap to resume.  The cache is outside the image.
  cache_dir <- "/var/cache/R-packages"
  use_cache <- dir.exists(cache_dir)
  dest <- if (use_cache) {
    file.path(cache_dir, basename(url))
  } else {
    tempfile(fileext = ".tar.gz")
  }
  if (!use_cache) on.exit(unlink(dest), add = TRUE)

  if (identical(source, "GitHub")) {
    repo <- file.path(tempdir(), paste0("src-", pkg))
    unlink(repo, recursive = TRUE, force = TRUE)
    message("[github]  ", pkg, " ", version, " @ ", ref)
    status <- system2("git", c("clone", "--quiet", github_ssh(url), repo))
    if (status != 0L) stop("git clone failed for ", pkg)
    status <- system2("git", c("-C", repo, "checkout", "--quiet", ref))
    if (status != 0L) stop("git checkout failed for ", pkg, " @ ", ref)
    on.exit(unlink(repo, recursive = TRUE, force = TRUE), add = TRUE)
    status <- system2("R", c("CMD", "INSTALL", "--no-multiarch",
                             "--with-keep.source", "-l", shQuote(lib),
                             shQuote(repo)))
  } else {
    message("[install] ", pkg, " ", version)
    status <- 0L
    if (!file.exists(dest) || file.size(dest) == 0) {
      ok <- fetch_tarball(url, dest)
      # A version that was current when the lockfile was generated can move to
      # CRAN's Archive later; fall back to the Archive path before failing.
      if (!ok && identical(source, "CRAN") && !grepl("/Archive/", url)) {
        alt <- sub("/src/contrib/([^/]+)$",
                   sprintf("/src/contrib/Archive/%s/\\1", pkg), url)
        message("retrying from CRAN Archive: ", alt)
        ok <- fetch_tarball(alt, dest)
      }
      if (!ok) stop("download failed for ", pkg, " ", version)
    }
    status <- system2("R", c("CMD", "INSTALL", "--no-multiarch",
                             "--with-keep.source", "-l", shQuote(lib),
                             shQuote(dest)))
  }

  if (status != 0L) stop("R CMD INSTALL failed for ", pkg, " ", version)
  invisible(TRUE)
}

for (i in order(pkgs$InstallOrder)) {
  install_one(pkgs$Package[[i]], pkgs$Version[[i]], pkgs$Source[[i]],
              pkgs$URL[[i]], pkgs$Ref[[i]])
}

message("All ", nrow(pkgs), " pinned R packages installed.")
