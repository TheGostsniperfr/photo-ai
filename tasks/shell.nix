{ pkgs ? import <nixpkgs> { } }:
pkgs.mkShell { packages = [ (pkgs.python3.withPackages (p: [ p.pillow p.pytest ])) ]; }
