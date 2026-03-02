from huggingface_hub import login
import sys

def main():
    print("Hugging Faceへログインします。")
    print("トークンは https://huggingface.co/settings/tokens から取得できます。")
    try:
        login()
        print("\nログインに成功しました。")
    except Exception as e:
        print(f"\nエラーが発生しました: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
