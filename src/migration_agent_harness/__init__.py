"""Migration benchmarking foundation; imports never start agents."""
def main():
    from .cli import main as cli_main
    return cli_main()
