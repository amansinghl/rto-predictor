"""AES-128-ECB phone normalize, matches ecom3-api ContactEncryption.php.

plaintext  -> encrypt + base64
ENC:<b64>  -> strip prefix
empty/nan  -> ""

same token either way so rolling phone rates group across feb-22 cutover.
php openssl_encrypt silently truncates key to 16 bytes — we match that.
"""
import os
import sys
import base64
import hashlib
from functools import lru_cache
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives import padding

ENC_PREFIX = "ENC:"


@lru_cache(maxsize=1)
def _key() -> bytes:
    return os.environ["CONTACT_ENCRYPTION_KEY"].encode()[:16]


def encrypt(plaintext: str) -> str:
    padder = padding.PKCS7(128).padder()
    padded = padder.update(plaintext.encode()) + padder.finalize()
    enc = Cipher(algorithms.AES(_key()), modes.ECB()).encryptor()
    return base64.b64encode(enc.update(padded) + enc.finalize()).decode()


def decrypt(value: str) -> str:
    if not value:
        return value
    s = value[len(ENC_PREFIX):] if value.startswith(ENC_PREFIX) else value
    try:
        ct = base64.b64decode(s, validate=True)
    except Exception:
        return value
    dec = Cipher(algorithms.AES(_key()), modes.ECB()).decryptor()
    padded = dec.update(ct) + dec.finalize()
    try:
        unpadder = padding.PKCS7(128).unpadder()
        return (unpadder.update(padded) + unpadder.finalize()).decode()
    except Exception:
        return value


def normalize(s) -> str:
    if s is None or s == "" or (isinstance(s, float) and s != s):
        return ""
    s = str(s).strip()
    if not s:
        return ""
    if s.startswith(ENC_PREFIX):
        return s[len(ENC_PREFIX):]
    return encrypt(s)


def phone_hash(s) -> str:
    tok = normalize(s)
    if not tok:
        return ""
    return hashlib.sha256(tok.encode()).hexdigest()[:16]


def main():
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(1)
    args = sys.argv[1:]
    mode = "hash"
    if args[0] in ("-d", "--decrypt"):
        mode = "decrypt"; args = args[1:]
    if not args:
        print(__doc__); sys.exit(1)
    arg = args[0]
    values = [l.strip() for l in sys.stdin if l.strip()] if arg == "-" else [arg]
    for v in values:
        if mode == "decrypt":
            print(decrypt(v))
        else:
            print(f"{v}\t{normalize(v)}\t{phone_hash(v)}")


if __name__ == "__main__":
    main()
