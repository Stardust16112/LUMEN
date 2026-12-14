def compare(name, lumen, nasa):
    err = (lumen - nasa) / nasa * 100
    print(f"{name:<18}{lumen:>12.5f}{nasa:>12.5f}{err:>+10.3f} %")