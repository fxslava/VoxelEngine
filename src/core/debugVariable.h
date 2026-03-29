#pragma once
#include "core/debugRegistry.h"

namespace core {

    class DebugVariable {
    public:
        DebugVariable(const std::string& name, DebugValue defaultValue, const std::string& description = "")
            : m_name(name), m_value(defaultValue), m_description(description) 
        {
            DebugRegistry::get().registerVar(this);
        }

        bool asBool() const { return std::get<bool>(m_value); }
        int asInt() const { return std::get<int>(m_value); }
        float asFloat() const { return std::get<float>(m_value); }
        int asEnum() const { return std::get<EnumData>(m_value).value; }
        
        void set(DebugValue newValue) { m_value = newValue; }
        const std::string& getName() const { return m_name; }
        DebugValue getValue() const { return m_value; }

    private:
        std::string m_name;
        std::string m_description;
        DebugValue m_value;
    };
}