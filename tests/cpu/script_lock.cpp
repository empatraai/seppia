#include "models/qwen4/script_lock.h"
#include "test_support.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;

std::string utf8_codepoint(int cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

std::string to_byte_unicode(std::string_view bytes) {
    static int codepoint_of_byte[256] = {};
    static bool init = false;
    if (!init) {
        init = true;
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            const bool printable =
                (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            codepoint_of_byte[b] = printable ? b : 256 + extra++;
        }
    }
    std::string out;
    for (const char ch : bytes) {
        out += utf8_codepoint(codepoint_of_byte[static_cast<unsigned char>(ch)]);
    }
    return out;
}

void test_script_classes() {
    const std::vector<std::string> bytes = {
        "Тест", "hello", " hello", "ТестEffective", "42", "", "привет!", "слово\n",
        "_GPU", "_", "snake_case", "\xE2\x80\x94", "\xE2\x80\x94typical",
    };
    std::vector<std::string> tokens;
    tokens.reserve(bytes.size());
    for (const std::string& raw : bytes) tokens.push_back(to_byte_unicode(raw));

    models::qwen4::script::Tables tables;
    models::qwen4::script::build_tables(tokens, tables);

    SEPPIA_TEST_EQ(tables.first[0], models::qwen4::script::kCyrillic);
    SEPPIA_TEST_EQ(tables.last[0], models::qwen4::script::kCyrillic);
    SEPPIA_TEST_EQ(tables.mixed[0], std::uint8_t{0});
    SEPPIA_TEST_EQ(tables.first_space[0], std::uint8_t{0});
    SEPPIA_TEST_EQ(tables.first_letter[0], models::qwen4::script::kCyrillic);
    SEPPIA_TEST_EQ(tables.last_break[0], std::uint8_t{0});

    SEPPIA_TEST_EQ(tables.first[1], models::qwen4::script::kLatin);
    SEPPIA_TEST_EQ(tables.last[1], models::qwen4::script::kLatin);
    SEPPIA_TEST_EQ(tables.first_upper[1], std::uint8_t{0});

    SEPPIA_TEST_EQ(tables.first[2], models::qwen4::script::kOther);
    SEPPIA_TEST_EQ(tables.last[2], models::qwen4::script::kLatin);
    SEPPIA_TEST_EQ(tables.first_space[2], std::uint8_t{1});
    SEPPIA_TEST_EQ(tables.first_letter[2], models::qwen4::script::kLatin);

    SEPPIA_TEST_EQ(tables.first[3], models::qwen4::script::kCyrillic);
    SEPPIA_TEST_EQ(tables.last[3], models::qwen4::script::kLatin);
    SEPPIA_TEST_EQ(tables.mixed[3], std::uint8_t{1});

    SEPPIA_TEST_EQ(tables.first[4], models::qwen4::script::kOther);
    SEPPIA_TEST_EQ(tables.last[4], models::qwen4::script::kOther);

    SEPPIA_TEST_EQ(tables.first[5], models::qwen4::script::kOther);
    SEPPIA_TEST_EQ(tables.last[5], models::qwen4::script::kOther);
    SEPPIA_TEST_EQ(tables.last_break[5], std::uint8_t{1});

    SEPPIA_TEST_EQ(tables.first[6], models::qwen4::script::kCyrillic);
    SEPPIA_TEST_EQ(tables.last[6], models::qwen4::script::kOther);

    SEPPIA_TEST_EQ(tables.last_break[7], std::uint8_t{1});

    SEPPIA_TEST_EQ(tables.first[8], models::qwen4::script::kOther);
    SEPPIA_TEST_EQ(tables.first_sep[8], std::uint8_t{1});
    SEPPIA_TEST_EQ(tables.only_sep[8], std::uint8_t{0});
    SEPPIA_TEST_EQ(tables.first_letter[8], models::qwen4::script::kLatin);
    SEPPIA_TEST_EQ(tables.first_upper[8], std::uint8_t{1});

    SEPPIA_TEST_EQ(tables.first_sep[9], std::uint8_t{1});
    SEPPIA_TEST_EQ(tables.only_sep[9], std::uint8_t{1});
    SEPPIA_TEST_EQ(tables.last_break[9], std::uint8_t{1});

    SEPPIA_TEST_EQ(tables.first_sep[10], std::uint8_t{0});
    SEPPIA_TEST_EQ(tables.only_sep[10], std::uint8_t{0});
    SEPPIA_TEST_EQ(tables.last_break[10], std::uint8_t{0});

    SEPPIA_TEST_EQ(tables.last_break[11], std::uint8_t{1});
    SEPPIA_TEST_EQ(tables.first_letter[12], models::qwen4::script::kLatin);
    SEPPIA_TEST_EQ(tables.first_upper[12], std::uint8_t{0});
}

void test_split_cyrillic_tail() {
    const std::vector<std::string> bytes = {"Тес", "\xD1\x82", "\xD1"};
    std::vector<std::string> tokens;
    tokens.reserve(bytes.size());
    for (const std::string& raw : bytes) tokens.push_back(to_byte_unicode(raw));

    models::qwen4::script::Tables tables;
    models::qwen4::script::build_tables(tokens, tables);

    SEPPIA_TEST_EQ(tables.last[0], models::qwen4::script::kCyrillic);
    SEPPIA_TEST_EQ(tables.first[1], models::qwen4::script::kCyrillic);
    SEPPIA_TEST_EQ(tables.last[2], models::qwen4::script::kCyrillic);
}

}  // namespace

int main() {
    test_script_classes();
    test_split_cyrillic_tail();
    return 0;
}