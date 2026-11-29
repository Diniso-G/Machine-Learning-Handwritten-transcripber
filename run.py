import sys

def main():
    argv = sys.argv[1:]
    cmd = "app"
    if argv and not argv[0].startswith("-"):
        cmd, argv = argv[0], argv[1:]

    if cmd == "train":
        from hw.trainer import main as train_main
        train_main(argv)
    elif cmd == "check":
        from hw.selfcheck import main as check_main
        check_main(argv)
    elif cmd == "app":
        import argparse
        p = argparse.ArgumentParser()
        p.add_argument("--share", action="store_true", help="create a public gradio.live link")
        p.add_argument("--port", type=int, default=7860)
        p.add_argument("--host", default="127.0.0.1")
        a = p.parse_args(argv)
        from app import build_ui
        build_ui().launch(share=a.share, server_port=a.port, server_name=a.host)
    else:
        print(__doc__)

if __name__ == "__main__":
    main()