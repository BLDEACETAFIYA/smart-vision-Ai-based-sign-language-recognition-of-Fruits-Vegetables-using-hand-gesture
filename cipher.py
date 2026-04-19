def caesar_cipher(text, shift, mode='encrypt'):
    result = ""
    
    # Adjust shift for decryption
    if mode == 'decrypt':
        shift = -shift

    for char in text:
        # Encrypt uppercase letters
        if char.isupper():
            result += chr((ord(char) - 65 + shift) % 26 + 65)
        # Encrypt lowercase letters
        elif char.islower():
            result += chr((ord(char) - 97 + shift) % 26 + 97)
        # Leave non-alphabet characters unchanged
        else:
            result += char

    return result


# Example usage
message = input("Enter your message: ")
shift = int(input("Enter shift value (e.g. 3): "))
mode = input("Enter mode ('encrypt' or 'decrypt'): ").strip().lower()

output = caesar_cipher(message, shift, mode)
print(f"\nResult ({mode}ed message): {output}")
